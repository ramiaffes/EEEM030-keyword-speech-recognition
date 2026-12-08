"""
features.py
Log-mel feature extraction and data handling for the hVd word task.

If a team member already owns feature extraction (Part 2), replace
extract_logmel() / load_dataset() with their functions and cite them in your
chapter; the rest of the Part 4 code only needs, per utterance,
    a (T, 80) float array of log-mel frames, an integer label 0..10,
    and (optionally) a speaker id for a speaker-independent split.

Settings follow the brief: 80 mel bins, 25 ms window, 10 ms hop.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np

WORDS = ["heed", "hid", "head", "had", "hard", "hud", "hod", "hoard", "hood", "who'd", "heard"]
# Table 1 of the brief uses indices 1..11; we use 0..10 internally (index - 1).
_ALIASES = {w: i for i, w in enumerate(WORDS)}
_ALIASES["whod"] = 9   # filenames may write who'd as whod / who_d / who-d (normalised below)

SR = 16000
WIN = int(0.025 * SR)   # 400 samples = 25 ms
HOP = int(0.010 * SR)   # 160 samples = 10 ms
N_FFT = 512             # next power of two >= WIN
N_MELS = 80
AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


def label_from_filename(path: str | Path) -> int:
    """Return the word index 0..10 from a filename.

    The brief says the filename contains both the index and the spelled-out
    word; we look for the word first, then fall back to a leading index 1..11.
    """
    stem = Path(path).stem.lower()
    stem = re.sub(r"who[\s_\-'’]?d", "whod", stem)       # normalise who'd variants
    tokens = [t for t in re.split(r"[^a-z0-9]+", stem) if t]
    hits = {_ALIASES[t] for t in tokens if t in _ALIASES}
    if len(hits) == 1:
        return hits.pop()
    m = re.match(r"^\D*?(\d{1,2})(?!\d)", stem)
    if m and 1 <= int(m.group(1)) <= 11:
        return int(m.group(1)) - 1
    raise ValueError(f"Cannot infer the word label from filename: {path}")


def speaker_from_filename(path: str | Path, regex: str | None) -> str | None:
    """Speaker id via a user-supplied regex with one capture group, e.g. r'spk(\\d+)'."""
    if regex is None:
        return None
    m = re.search(regex, Path(path).stem, flags=re.IGNORECASE)
    return m.group(1) if m else None


def extract_logmel(path: str | Path, sr: int = SR) -> np.ndarray:
    """Audio file -> log-mel spectrogram, shape (T, 80), natural log of power."""
    import librosa
    y, _ = librosa.load(str(path), sr=sr, mono=True)     # resample to 16 kHz
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, win_length=WIN, hop_length=HOP,
        n_mels=N_MELS, fmin=20, fmax=sr / 2, power=2.0, center=True)
    return np.log(mel + 1e-10).T.astype(np.float32)       # (n_mels, T) -> (T, n_mels)


def load_dataset(data_dir: str | Path, speaker_regex: str | None = None,
                 cache: str | Path | None = None):
    """Walk data_dir recursively, extract log-mels. Returns dict with
    feats (list of (T,80)), labels (int array), speakers (list), paths (list)."""
    if cache is not None and Path(cache).exists():
        d = np.load(cache, allow_pickle=True)
        return dict(feats=list(d["feats"]), labels=d["labels"],
                    speakers=list(d["speakers"]), paths=list(d["paths"]))
    paths = sorted(p for p in Path(data_dir).rglob("*") if p.suffix.lower() in AUDIO_EXT)
    if not paths:
        raise FileNotFoundError(f"No audio files under {data_dir}")
    feats, labels, speakers = [], [], []
    for p in paths:
        feats.append(extract_logmel(p))
        labels.append(label_from_filename(p))
        speakers.append(speaker_from_filename(p, speaker_regex))
    out = dict(feats=feats, labels=np.array(labels), speakers=speakers,
               paths=[str(p) for p in paths])
    if cache is not None:
        np.savez(cache, feats=np.array(feats, dtype=object), labels=out["labels"],
                 speakers=np.array(speakers, dtype=object), paths=np.array(out["paths"]))
    return out


def split_indices(labels, speakers, seed: int = 0, frac=(0.7, 0.15, 0.15)):
    """Train/val/test split. Speaker-independent when speaker ids are known
    (no speaker appears in two subsets); otherwise a stratified random split."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    if speakers is not None and all(s is not None for s in speakers):
        spk = np.array(sorted(set(speakers)))
        rng.shuffle(spk)
        n_tr = int(round(frac[0] * len(spk)))
        n_va = max(1, int(round(frac[1] * len(spk))))
        groups = [set(spk[:n_tr]), set(spk[n_tr:n_tr + n_va]), set(spk[n_tr + n_va:])]
        return [np.array([i for i in range(n) if speakers[i] in g]) for g in groups]
    warnings.warn("No speaker ids: using a stratified random split, which is NOT "
                  "speaker-independent. Pass --speaker-regex once the filename format is known.")
    tr, va, te = [], [], []
    for c in np.unique(labels):
        idx = rng.permutation(np.where(labels == c)[0])
        a = int(round(frac[0] * len(idx)))
        b = a + int(round(frac[1] * len(idx)))
        tr += list(idx[:a]); va += list(idx[a:b]); te += list(idx[b:])
    return [np.array(sorted(x)) for x in (tr, va, te)]


def pad_batch(feats: list[np.ndarray]):
    """List of (T_i, F) -> padded (B, T_max, F) array and lengths (B,)."""
    lengths = np.array([f.shape[0] for f in feats])
    B, T, F = len(feats), lengths.max(), feats[0].shape[1]
    X = np.zeros((B, T, F), dtype=np.float32)
    for i, f in enumerate(feats):
        X[i, :len(f)] = f
    return X, lengths


def frame_energy_db(logmel: np.ndarray) -> np.ndarray:
    """Per-frame energy in dB from a natural-log mel spectrogram (T, F)."""
    return 10.0 * np.log10(np.exp(logmel).sum(axis=1) + 1e-12)


def speech_region(logmel: np.ndarray, below_max_db: float = 30.0):
    """Boolean mask of frames within `below_max_db` dB of the loudest frame."""
    e = frame_energy_db(logmel)
    return e > (e.max() - below_max_db)
