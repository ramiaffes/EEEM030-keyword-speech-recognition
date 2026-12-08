"""
synth_hvd.py
STAND-IN DATA ONLY. A crude formant synthesiser that makes /h V d/ tokens for
the 11 words, so the Part 4 pipeline can be run and debugged before the real
development data are to hand. Results on these files must NOT be reported as
results on the coursework data.

Each token: leading silence, /h/ (aspiration noise shaped by the vowel's
formants), the vowel (glottal pulse train through three formant resonators),
formant transitions toward the /d/ locus, a stop closure, a release burst,
trailing silence. Speakers differ in F0 and in a vocal-tract scale factor.
Formant targets are approximate values for Southern British English vowels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from features import WORDS

SR = 16000
#            F1    F2    F3    long vowel?
FORMANTS = {
    "heed":  (280, 2250, 2900, True),
    "hid":   (390, 1990, 2550, False),
    "head":  (580, 1800, 2500, False),
    "had":   (780, 1600, 2450, False),
    "hard":  (680, 1100, 2450, True),
    "hud":   (640, 1230, 2500, False),
    "hod":   (560,  940, 2450, False),
    "hoard": (440,  750, 2450, True),
    "hood":  (400, 1100, 2350, False),
    "who'd": (300, 1450, 2300, True),
    "heard": (500, 1400, 2400, True),
}
D_LOCUS = (250, 1750, 2600)
BW = (80, 110, 160)
BLOCK = 80  # 5 ms blocks for time-varying filtering


def _resonator(F, bw):
    r = np.exp(-np.pi * bw / SR)
    c = 2 * r * np.cos(2 * np.pi * F / SR)
    a = np.array([1.0, -c, r * r])
    return np.array([a.sum()]), a          # unity gain at DC


def _formant_filter(x, tracks):
    """Cascade of 3 resonators whose centre frequencies follow tracks (3, N)."""
    y = x.copy()
    for k in range(3):
        out = np.zeros_like(y)
        zi = np.zeros(2)
        for s in range(0, len(y), BLOCK):
            b, a = _resonator(tracks[k, s], BW[k])
            out[s:s + BLOCK], zi = lfilter(b, a, y[s:s + BLOCK], zi=zi)
        y = out
    return y


def synth_token(word, f0=120.0, scale=1.0, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    F1, F2, F3, long_v = FORMANTS[word]
    target = np.array([F1, F2, F3]) * scale * rng.uniform(0.96, 1.04, 3)
    locus = np.array(D_LOCUS) * scale
    n = lambda sec: int(sec * SR)
    lead, h_len = n(rng.uniform(0.08, 0.25)), n(rng.uniform(0.05, 0.09))
    v_len = n((0.26 if long_v else 0.14) * rng.uniform(0.85, 1.15))
    trans = n(0.045)
    clos, burst, tail = n(rng.uniform(0.04, 0.07)), n(0.012), n(rng.uniform(0.08, 0.25))

    # formant tracks over /h/ + vowel: steady, then glide toward the /d/ locus
    N = h_len + v_len
    tracks = np.repeat(target[:, None], N, axis=1)
    ramp = np.linspace(0, 1, trans)[None, :]
    tracks[:, N - trans:] = target[:, None] * (1 - ramp) + locus[:, None] * ramp

    # source: aspiration noise for /h/, glottal pulses for the vowel
    t = np.arange(N) / SR
    f0_track = f0 * (1.05 - 0.15 * t / t[-1]) * (1 + 0.01 * rng.standard_normal(N))
    phase = np.cumsum(f0_track / SR)
    pulses = (np.diff(np.floor(phase), prepend=0) > 0).astype(float)
    glottal = lfilter([1.0], [1.0, -1.94, 0.9409], pulses)          # spectral tilt
    glottal /= np.abs(glottal).max() + 1e-9
    env_v = np.zeros(N); env_v[h_len:] = 1.0
    env_v[h_len:h_len + n(0.02)] = np.linspace(0, 1, n(0.02))
    env_v[-n(0.02):] *= np.linspace(1, 0.3, n(0.02))
    env_h = np.zeros(N); env_h[:h_len] = np.hanning(2 * h_len)[:h_len] * 0.25
    src = glottal * env_v + rng.standard_normal(N) * env_h
    src = np.diff(src, prepend=0)                                     # lip radiation
    voiced = _formant_filter(src, tracks)
    voiced /= np.abs(voiced).max() + 1e-9

    b = rng.standard_normal(burst) * np.hanning(burst) * 0.3
    b = lfilter([1, -0.95], [1], b)                                    # high-pass-ish burst
    y = np.concatenate([np.zeros(lead), voiced * 0.8, np.zeros(clos), b, np.zeros(tail)])
    y += rng.standard_normal(len(y)) * 10 ** (-rng.uniform(30, 45) / 20) * 0.8  # background
    return (y / (np.abs(y).max() + 1e-9) * 0.9).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="synthetic_hvd")
    ap.add_argument("--speakers", type=int, default=24)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import soundfile as sf
    rng = np.random.default_rng(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    for s in range(args.speakers):
        scale = rng.uniform(0.92, 1.25)                     # vocal-tract size
        f0 = 95 * scale ** 3.2 * rng.uniform(0.9, 1.1)      # bigger scale -> higher F0
        for i, w in enumerate(WORDS):
            for r in range(args.reps):
                y = synth_token(w, f0=f0, scale=scale, rng=rng)
                sf.write(out / f"{i + 1:02d}_{w}_spk{s:02d}_r{r}.wav", y, SR)
    print(f"wrote {args.speakers * len(WORDS) * args.reps} files to {out}/")


if __name__ == "__main__":
    main()
