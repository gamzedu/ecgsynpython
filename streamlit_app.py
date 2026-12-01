import math
import streamlit as st
import numpy as np
from matplotlib.figure import Figure
from scipy.fft import ifft
from scipy import signal
import scipy.integrate as integrate

J = 1j

# ======================================================================
# PRESETS CLINIQUES
# ======================================================================
# Chaque onde = (nom, ti [degrés], ai, bi), comme les listes ti/ai/bi d'ecgsyn.
# Repère : l'amplitude réelle d'une onde dans le modèle est ~ ai * bi^2
# (R = 30 * 0.1^2 = 0.30 ; T = 0.75 * 0.4^2 = 0.12 ; Q = -5 * 0.1^2 = -0.05).
#
# kind = "sinus" : rythme organisé, généré par ecgsyn (modèle dynamique PQRST)
# kind = "vf"    : fibrillation ventriculaire, pas de QRS -> généré par vfsyn
#
# Paramètres propres aux troubles du rythme :
#   rrjitter : irrégularité battement par battement des intervalles RR (fraction de RR)
#   fwave    : amplitude (mV) des ondes fibrillatoires. En FA : ondes f sur la ligne de base.
#              En FV : amplitude de toute la courbe (grosses mailles ~0.6 mV, fines ~0.15 mV).

HEALTHY_WAVES = [
    ("P", -70, 1.2, 0.25),
    ("Q", -15, -5.0, 0.10),
    ("R", 0, 30.0, 0.10),
    ("S", 15, -7.5, 0.10),
    ("T", 100, 0.75, 0.40),
]

# Valeurs par défaut d'un preset (= cœur sain) ; chaque preset ne liste que ses écarts
PRESET_BASE = dict(kind="sinus", hrmean=70, hrstd=1.0, lfhfratio=0.6,
                   rrjitter=0.0, fwave=0.0, anoise=0.0, waves=HEALTHY_WAVES)

PRESETS = {
    "Healthy heart": dict(),

    # Pas d'onde P (activité auriculaire désorganisée), RR "irrégulièrement irrégulier",
    # ondes f (4-8 Hz) sur la ligne de base, fréquence ventriculaire souvent rapide.
    "Atrial fibrillation": dict(
        hrmean=110, hrstd=2.0, rrjitter=0.22, fwave=0.06,
        waves=[("P", -70, 0.0, 0.25)] + HEALTHY_WAVES[1:]),

    # Plus aucun QRS ni onde T : oscillations chaotiques 3-7 Hz d'amplitude variable.
    "Ventricular fibrillation": dict(
        kind="vf", rrjitter=0.30, fwave=0.6, waves=[]),

    # Tachycardie sinusale : rythme rapide et très régulier, repos P-T raccourci
    # (le modèle comprime déjà les ondes avec la fréquence).
    "Tachycardia": dict(
        hrmean=150, hrstd=0.5, lfhfratio=0.3),

    # Infarctus avec sus-décalage du segment ST (STEMI) : onde Q pathologique profonde
    # et large, R diminuée, segment ST surélevé en dôme englobant l'onde T.
    "Myocardial infarction (STEMI)": dict(
        hrmean=85, hrstd=1.5,
        waves=[("P", -70, 1.2, 0.25),
               ("Q", -15, -8.0, 0.12),
               ("R", 0, 26.0, 0.10),
               ("S", 15, -3.0, 0.10),
               ("T", 100, 0.9, 0.40),
               ("ST", 45, 0.7, 0.30)]),

    # AVC : ondes T « cérébrales » (profondes, larges, inversées), QT allongé,
    # onde U, bradycardie sinusale avec variabilité élevée.
    "Stroke (AVC)": dict(
        hrmean=58, hrstd=2.5, lfhfratio=0.8,
        waves=[("P", -70, 1.2, 0.25),
               ("Q", -15, -5.0, 0.10),
               ("R", 0, 30.0, 0.10),
               ("S", 15, -7.5, 0.10),
               ("T", 118, -0.9, 0.40),
               ("U", 165, 0.6, 0.25)]),
}

DEFAULT_PRESET = "Healthy heart"
DEFAULT_WAVE_NAMES = ["P", "Q", "R", "S", "T", "U", "V", "W"]


def preset_params(name):
    '''Paramètres complets d'un preset : PRESET_BASE (cœur sain) + écarts du preset'''
    if name not in PRESETS:
        raise ValueError(f"preset inconnu : {name!r}. Choix : {list(PRESETS)}")
    return {**PRESET_BASE, **PRESETS[name]}


def ecg_from_preset(name, sfecg=256, duration=10, sfint=512, **overrides):
    '''
    Génère l'ECG d'un preset. Les arguments explicites (hrmean=..., fwave=...) l'emportent.
    ex. s, peaks = ecg_from_preset("Atrial fibrillation", duration=8)
    '''
    p = preset_params(name)
    p.update(overrides)
    if p["kind"] == "vf":
        s = vfsyn(sfecg, duration + 1, p["fwave"], irregularity=p["rrjitter"],
                  anoise=p["anoise"])
        return s, -np.ones(len(s))
    ti = [w[1] for w in p["waves"]]
    ai = [w[2] for w in p["waves"]]
    bi = [w[3] for w in p["waves"]]
    return ecgsyn(sfecg, calc_N(p["hrmean"], duration), p["anoise"], p["hrmean"],
                  p["hrstd"], p["lfhfratio"], sfint, ti, ai, bi,
                  rrjitter=p["rrjitter"], fwave=p["fwave"])


# ======================================================================
# FIBRILLATION (ondes f de la FA, courbe de la FV)
# ======================================================================

def _lowpass_noise(n, fs, fc, rng, burn_s=4.0):
    '''Bruit gaussien passe-bas (coupure fc, Hz), d'écart-type 1 (transitoire du filtre jeté)'''
    nb = int(burn_s * fs)
    sos = signal.butter(2, fc, btype="low", fs=fs, output="sos")
    x = signal.sosfilt(sos, rng.standard_normal(n + nb))[nb:]
    return x / (np.std(x) + 1e-12)


def fibrillation_signal(n, fs, freq=6.0, irregularity=0.25, rng=None):
    '''
    Oscillation chaotique normalisée dans [-1, 1] :
    fréquence instantanée qui dérive autour de 'freq' (Hz), forme non sinusoïdale
    (harmoniques 2 et 3) et enveloppe d'amplitude irrégulière.
    '''
    if rng is None:
        rng = np.random.default_rng(np.random.randint(2**31))
    f = freq * (1 + irregularity * _lowpass_noise(n, fs, 0.8, rng))
    f = np.clip(f, 0.3 * freq, 2.0 * freq)
    phase = 2 * np.pi * np.cumsum(f) / fs + 2 * np.pi * rng.random()
    x = np.sin(phase) + 0.4 * np.sin(2 * phase + 1.3) + 0.2 * np.sin(3 * phase + 0.4)
    env = np.clip(1 + 0.5 * _lowpass_noise(n, fs, 0.5, rng), 0.25, None)
    x = env * x
    return x / np.max(np.abs(x))


def vfsyn(sfecg=256, duration=6, amp=0.6, freq=5.0, irregularity=0.3, anoise=0):
    '''
    Fibrillation ventriculaire : aucun complexe QRS, oscillations désorganisées
    de 3 à 7 Hz. amp = amplitude (mV) : ~0.6 grosses mailles, ~0.15 fines mailles.
    '''
    n = int(duration * sfecg)
    s = amp * fibrillation_signal(n, sfecg, freq, irregularity)
    return s + anoise * (2 * np.random.rand(n) - 1)


'''
ecgsyn implementation
function [s, ipeaks] = ecgsyn(sfecg,N,Anoise,hrmean,hrstd,lfhfratio,sfint,ti,ai,bi)
sfecg: sampling freq ecg
N: heart beat number
anoise: additive noise
hrmean
hrstd
lfhfratio: LF/HF ratio
sfint: internal sampling frequency
ti: angles of extremea [-70 -15 0 15 100] degrees
ai = z-position of extrema [1.2 -5 30 -7.5 0.75]
bi = Gaussian width of peaks [0.25 0.1 0.1 0.1 0.4]
rrjitter: (ajout) irrégularité RR battement par battement, fraction de RR (FA : ~0.2)
fwave: (ajout) amplitude (mV) des ondes fibrillatoires ajoutées à la ligne de base
fwave_freq: (ajout) fréquence centrale des ondes f (Hz)

====================================================================
Original copyrights:

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program; if not, write to the Free Software
Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA

ecgsyn.m and its dependents are freely availble from Physionet -
http://www.physionet.org/ - please report any bugs to the authors above.
====================================================================
'''
def ecgsyn(sfecg=256,
           N=256,
           anoise=0,
           hrmean=60,
           hrstd=1,
           lfhfratio=0.6,
           sfint=512,
           ti=[-70, -15, 0, 15, 100],
           ai=[1.2, -5, 30, -7.5, 0.75], # PQRST
           bi=[0.25, 0.1, 0.1, 0.1, 0.4], # PQRST
           rrjitter=0.0,
           fwave=0.0,
           fwave_freq=6.0
           ):

    # rr: rr process
    # sfint: Internal sampling frequency[Hertz]
    # Order of extrema: [P Q R S T]
    # ti = angles of extrema[radians]
    # ai = z - position of extrema
    # bi = Gaussian width of peaks

    # adjust extrema parameters for mean heart rate
    hrfact = math.sqrt(hrmean / 60)
    hrfact2 = math.sqrt(hrfact)
    bi = [b*hrfact for b in bi]

    ti = [tii*np.pi/180 for tii in ti]
    # Convert angular positions to radians

    # Preserve original ECGSYN scaling for PQRST,
    # while supporting additional waves.
    if len(ti) >= 5:

        ti = ti.copy()

        ti[0] *= hrfact2
        ti[1] *= hrfact
        ti[3] *= hrfact
        ti[4] *= hrfact2

    # check that sfint is an integer multiple of sfecg
    q = np.round(sfint/sfecg)
    qd = sfint//sfecg
    if not q == qd:
        print('sfint must be integer multiple of sfecg')
        return

    # define frequency parameters for rr process
    # flo and fhi correspond to the Mayer waves and ressp.PIratory rate respectively
    flo = 0.1
    fhi = 0.25
    flostd = 0.01
    fhistd = 0.01

    # calculate time scales for rr and total output
    sampfreqrr = 1
    trr = 1 / sampfreqrr
    tstep = 1 / sfecg
    rrmean = (60 / hrmean)
    Nrr = 2 ** (math.ceil(np.log2(N * rrmean / trr)))

    # compute rr process
    rr0 = rrprocess(flo, fhi, flostd, fhistd, lfhfratio, hrmean, hrstd, sampfreqrr, Nrr)

    # upsample rr time series from 1 Hz to sfint Hz
    idx = np.arange(0.0, len(rr0), 1.0)
    idx_interp = np.arange(0.0, len(rr0), 1/sfint)
    rr = np.interp(idx_interp, idx, rr0)

    # make the rr n time series
    dt = 1 / sfint
    rrn = np.zeros(len(rr))
    tecg = 0

    i = 0
    while i < len(rr):
        rr_beat = rr[i]
        if rrjitter > 0:
            # intervalle RR irrégulier battement par battement (ex. fibrillation atriale)
            rr_beat = max(rr_beat * (1 + rrjitter * np.random.randn()), 0.2)
        tecg += rr_beat
        ip = int(np.round(tecg / dt))-1
        for ii in np.arange(i, ip):
            if ii >= len(rr):
                break
            rrn[ii] = rr_beat
        i = ip
    Nt = len(rr)-1

    x0 = [1, 0, 0.04]
    Tspan = np.arange(0, (Nt)*dt, dt)

    '''ode with dop853'''
    # solver = integrate.ode(desrivecgsyn)
    # solver.set_integrator('dop853')
    # solver.set_f_params([], rrn, sfint, ti, ai, bi)
    # t0 = 0.0
    # solver.set_initial_value(x0, t0)
    # X0 = np.empty((len(Tspan), 3))
    # X0[0] = x0
    # k = 1
    # while solver.successful() and solver.t < (Nt-1)*dt:
    #     solver.integrate(Tspan[k])
    #     X0[k] = solver.y
    #     k += 1

    X0 = integrate.odeint(desrivecgsyn, x0, Tspan, args=([], rrn, sfint, ti, ai, bi))

    # downsample to required sfecg
    X = X0[::int(q)]

    # extract R - peaks times

    ipeaks = detectpeaks(X, ti, sfecg, ai)

    # Scale signal to line between - 0.4 and 1.2 mV
    z = [xx[2] for xx in X]
    zmin = np.min(z)
    zmax = np.max(z)
    zrange = zmax - zmin
    z = (z - zmin) * (1.6) / zrange - 0.4

    # ondes fibrillatoires (FA) : ajoutées après la mise à l'échelle, donc en mV réels
    if fwave > 0:
        z = z + fwave * fibrillation_signal(len(z), sfecg, fwave_freq, 0.3)

    # include additive uniformly distributed measurement noise
    eta = 2 * np.random.rand(len(z)) - 1
    s = z + anoise * eta

    return (s, ipeaks)

def rrprocess(flo, fhi, flostd, fhistd, lfhfratio, hrmean, hrstd, sfrr, n):
    w1 = 2*np.pi*flo
    w2 = 2*np.pi*fhi
    c1 = 2*np.pi*flostd
    c2 = 2*np.pi*fhistd
    sig2 = 1
    sig1 = lfhfratio
    rrmean = 60/hrmean
    rrstd = 60*hrstd/(hrmean*hrmean)

    df = sfrr/n
    w = np.arange(0, n)*2*np.pi*df
    dw1 = w-w1
    dw2 = w-w2

    Hw1 = sig1*np.exp(-0.5*(dw1/c1)**2)/np.sqrt(2*np.pi*c1**2)
    Hw2 = sig2*np.exp(-0.5*(dw2/c2)**2)/np.sqrt(2*np.pi*c2**2)
    Hw = Hw1 + Hw2
    Hw0 = []
    for h in Hw[0:n//2]:
        Hw0.append(h)
    for h in Hw[n//2-1::-1]:
        Hw0.append(h)
    Sw = [sfrr/2*np.sqrt(h) for h in Hw0]

    ph0 = 2*np.pi*np.random.rand(n//2-1)
    ph = []
    ph.append(0)
    for v in ph0:
        ph.append(v)
    ph.append(0)
    for v in ph0[::-1]:
        ph.append(-v)
    SwC = [Sw[m]*np.exp(J*ph[m]) for m in range(len(Sw))]
    x = (1/n)*np.real(ifft(SwC))

    xstd = np.std(x)

    ratio = rrstd/xstd

    rr = rrmean + x*ratio

    return rr

def detectpeaks(X, thetap, sfecg, ai):
    N = len(X)
    n_peaks = len(thetap)

    detected = -1 * np.ones(N)

    theta = np.array([
        np.arctan2(X[m][1], X[m][0])
        for m in range(N)
    ])

    ind0 = -1 * np.ones(N)

    # Associate angular positions with waveform peaks
    for i in range(N - 1):
        for j in range(n_peaks):

            target = thetap[j]

            if theta[i] <= target <= theta[i + 1]:
                if abs(target - theta[i]) < abs(theta[i + 1] - target):
                    ind0[i] = j
                else:
                    ind0[i + 1] = j

    d = max(2, int(np.ceil(sfecg / 64)))

    z = np.array([xx[2] for xx in X])

    # Find the local extremum corresponding to each wave
    for i in range(n_peaks):

        # onde absente (ex. onde P en fibrillation atriale) : rien à marquer
        if abs(ai[i]) < 0.05:
            continue

        indices = np.where(ind0 == i)[0]

        for idx in indices:

            start = max(0, idx - d)
            end = min(N, idx + d + 1)

            segment = z[start:end]

            # Positive amplitude -> maximum
            # Negative amplitude -> minimum
            if ai[i] >= 0:
                peak_idx = start + np.argmax(segment)
            else:
                peak_idx = start + np.argmin(segment)

            detected[peak_idx] = i

    return detected

def desrivecgsyn(y0, t, flag, rr, sfint, ti, ai, bi):
# def desrivecgsyn(t, y0, flag, rr, sfint, ti, ai, bi):
    # function dxdt = derivsecgsyn(t, x, flag, rr, sfint, ti, ai, bi)
    # dxdt = derivsecgsyn(t, x, flag, rr, sampfreq, ti, ai, bi)
    # ODE file for generating the synthetic ECG
    # This file provides dxdt = F(t, x) taking input paramters:
    # rr: rr process
    # sfint: Internal sampling frequency[Hertz]
    # Order of extrema: [P Q R S T]
    # ti = angles of extrema[radians]
    # ai = z - position of extrema
    # bi = Gaussian width of peaks

    # Copyright(c) 2003 by Patrick McSharry & Gari Clifford, All Rights Reserved
    # See IEEE Transactions On Biomedical Engineering, 50(3), 289 - 294, March 2003.
    # Contact P.McSharry(patrick AT mcsharry DOT net) or % G.D.Clifford(gari AT mit DOT edu)

    xi = np.cos(ti)
    yi = np.sin(ti)
    ta = np.arctan2(y0[1], y0[0])
    r0 = 1
    a0 = 1.0 - np.sqrt(y0[0] ** 2 + y0[1]**2 ) / r0
    ip = int(np.floor(t * sfint))
    ip = np.clip(ip, 0, len(rr)-1)
    w0 = 2 * np.pi / rr[ip]

    w0 = 2 * np.pi / rr[ip]

    fresp = 0.25
    zbase = 0.005 * np.sin(2 * np.pi * fresp * t)

    dx1dt = a0 * y0[0] - w0 * y0[1]
    dx2dt = a0 * y0[1] + w0 * y0[0]

    # dti = np.remainder(ta - ti, 2 * np.pi)
    #dti = [ta-tii for tii in ti]
    dti = np.arctan2(
    np.sin(ta - np.asarray(ti)),
    np.cos(ta - np.asarray(ti)))
    for m in range(len(dti)):
        if dti[m] >= 0:
            dti[m] = np.remainder(dti[m], 2*np.pi)
        else:
            dti[m] = -np.remainder(-dti[m],2*np.pi)

    dx3dt = -np.sum([ai[m]*dti[m]*np.exp(-0.5*(dti[m]/bi[m])**2) for m in range(len(ai))]) - 1.0*(y0[2]-zbase)

    return [dx1dt, dx2dt, dx3dt]


def calc_N(hrmean,time_to_draw):
    return max(np.ceil(hrmean/60*time_to_draw),3)


# ======================================================================
# APPLICATION STREAMLIT
# ======================================================================

COLORS = ["#2878B5", "#E69F00", "#D62728", "#2CA02C",
          "#9467BD", "#17BECF", "#8C564B", "#E377C2"]
SFECG = 256


@st.cache_data(max_entries=100)
def generate(kind, duration, hrmean, hrstd, lfhfratio, rrjitter, fwave, anoise, waves, seed):
    """Calcule un ECG (mis en cache ; même graine = même tracé)."""
    np.random.seed(seed)
    if kind == "vf":
        s = vfsyn(SFECG, duration + 1, fwave, irregularity=rrjitter, anoise=anoise)
        return s, -np.ones(len(s))
    return ecgsyn(SFECG, calc_N(hrmean, duration), anoise, hrmean, hrstd, lfhfratio,
                  512, [w[1] for w in waves], [w[2] for w in waves],
                  [w[3] for w in waves], rrjitter=rrjitter, fwave=fwave)


def plot_ecg(s, peaks, waves, duration, title):
    s = s[:int(duration * SFECG)]
    peaks = peaks[:len(s)]
    t = np.arange(len(s)) / SFECG

    fig = Figure(figsize=(14, 4))
    ax = fig.subplots()
    ax.plot(t, s, color="#B22222", linewidth=1.2)
    for i, wave in enumerate(waves):
        idx = np.where(peaks == i)[0]
        if len(idx):
            ax.scatter(t[idx], s[idx], color=COLORS[i], s=28, label=wave[0], zorder=5)

    ymin, ymax = min(-1, s.min() - 0.2), max(2, s.max() + 0.2)
    ax.set_xlim(0, duration)
    ax.set_ylim(ymin, ymax)

    # papier ECG
    ax.set_xticks(np.arange(0, duration + 0.001, 0.2))
    ax.set_xticks(np.arange(0, duration, 0.04), minor=True)
    ax.set_yticks(np.arange(np.floor(ymin), ymax, 0.2))
    ax.set_yticks(np.arange(np.floor(ymin), ymax, 0.04), minor=True)
    ax.grid(which="major", color="#E6A0A0", linewidth=0.5)
    ax.grid(which="minor", color="#F5DADA", linewidth=0.2)
    ax.tick_params(which="both", length=0, labelsize=7)

    ax.set_title(title)
    ax.set_xlabel("Temps (s)")
    ax.set_ylabel("Amplitude (mV)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper right", ncol=4, fontsize=8)
    fig.tight_layout()
    return fig


def main():
    st.set_page_config(page_title="ECG synthétique", layout="wide")
    st.title("ECG synthétique (ECGSYN)")
    st.caption("Simulation pédagogique : ne sert pas au diagnostic.")

    if "seed" not in st.session_state:
        st.session_state.seed = 0
        st.session_state.version = 0

    with st.sidebar:
        name = st.selectbox("Profil clinique", list(PRESETS))
        duration = st.slider("Durée (s)", 1, 10, 5)
        if st.button("Nouveau tracé"):
            st.session_state.seed += 1
        if st.button("Réinitialiser les réglages"):
            st.session_state.version += 1

        p = preset_params(name)
        k = f"{name}-{st.session_state.version}"

        def slider(label, vmin, vmax, value, key, step=0.01):
            return st.slider(label, float(vmin), float(vmax), float(value),
                             step=float(step), key=f"{k}-{key}")

        hrmean, hrstd, lfhf = p["hrmean"], p["hrstd"], p["lfhfratio"]
        if p["kind"] == "sinus":
            hrmean = slider("Fréquence cardiaque (bpm)", 40, 180, hrmean, "hr", 1)
            hrstd = slider("Variabilité FC", 0, 10, hrstd, "std", 0.1)
            lfhf = slider("Rapport LF/HF", 0.1, 3, lfhf, "lfhf", 0.1)
        rrjitter = slider("Irrégularité", 0, 0.4, p["rrjitter"], "jit")
        fwave = slider("Amplitude fibrillation (mV)", 0, 1, p["fwave"], "fw")
        anoise = slider("Bruit", 0, 0.5, p["anoise"], "noise")

    waves = []
    if p["kind"] == "sinus":
        with st.expander("Éditeur des ondes (position, amplitude, largeur)"):
            n = int(st.number_input("Nombre d'ondes", 1, 8, len(p["waves"]), key=f"{k}-n"))
            for i in range(n):
                if i < len(p["waves"]):
                    label, ti, ai, bi = p["waves"][i]
                else:
                    label, ti, ai, bi = DEFAULT_WAVE_NAMES[i], 60, 2.0, 0.2
                c1, c2, c3 = st.columns(3)
                with c1:
                    ti = slider(f"{label} : position (°)", -180, 180, ti, f"ti{i}", 1)
                with c2:
                    ai = slider(f"{label} : amplitude", -30, 35, ai, f"ai{i}", 0.05)
                with c3:
                    bi = slider(f"{label} : largeur", 0.02, 0.5, bi, f"bi{i}")
                waves.append((label, ti, ai, bi))

    seed = st.session_state.seed
    s, peaks = generate(p["kind"], duration, hrmean, hrstd, lfhf, rrjitter,
                        fwave, anoise, tuple(waves), seed)
    st.pyplot(plot_ecg(s, peaks, waves, duration, name))

    if st.checkbox("Afficher les courbes de référence de tous les profils"):
        for other in PRESETS:
            q = preset_params(other)
            s, peaks = generate(q["kind"], duration, q["hrmean"], q["hrstd"],
                                q["lfhfratio"], q["rrjitter"], q["fwave"],
                                q["anoise"], tuple(q["waves"]), seed)
            st.pyplot(plot_ecg(s, peaks, q["waves"], duration, other))


if __name__ == "__main__":
    main()
    
    
    
'''code du spo2'''


