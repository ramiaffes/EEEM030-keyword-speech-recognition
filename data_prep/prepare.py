"""Build the EEEM030 CW2 feature files from the two original MP3 archives.

python prepare.py --dev DEVELOPMENT.zip --evaluation EVALUATION.zip --out prepared
Dependencies: Python >=3.9, NumPy, Pillow and VLC 3.x (command-line decoding).
"""
import argparse
import csv
import hashlib
import json
import platform
import re
import shutil
import subprocess
import tempfile
import wave
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np

WORDS = "heed hid head had hard hud hod hoard hood whod heard".split()
RATE, WINDOW, HOP, FFT, BINS = 16000, 400, 160, 512, 80
DEV = re.compile(r"sp(\d+)a_w(\d{2})_([a-z]+)\.mp3")
EVAL = re.compile(r"sp0w(\d{2})r(\d{2})_([a-z]+)\.mp3")
SEED = 30


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_archive(path, role, folder):
    rows = []
    seen = set()
    with ZipFile(path) as archive:
        for info in sorted(archive.infolist(), key=lambda z: z.filename):
            parts = Path(info.filename).parts
            if info.is_dir() or any(x.startswith('.') or x == '__MACOSX' for x in parts):
                continue
            name = parts[-1]
            match = (DEV if role == 'development' else EVAL).fullmatch(name)
            if not match or name in seen:
                raise ValueError(f'Unexpected or duplicate member: {info.filename}')
            seen.add(name)
            first, second, word = match.groups()
            word_id = int(second if role == 'development' else first)
            if not 1 <= word_id <= len(WORDS) or WORDS[word_id-1] != word:
                raise ValueError(f'Inconsistent word/index pair: {name}')
            data = archive.read(info)
            (folder/name).write_bytes(data)
            rows.append(dict(filename=name, source=role, word=word, label=word_id-1,
                             speaker_id=('sp'+first if role == 'development' else ''),
                             eval_recording_code=(second if role == 'evaluation' else ''),
                             mp3_sha256=sha(data)))
    return rows


def find_vlc(explicit):
    for path in (explicit, shutil.which('vlc'), shutil.which('cvlc'),
                 '/Applications/VLC.app/Contents/MacOS/VLC'):
        if path and Path(path).is_file():
            return str(path)
    raise SystemExit('Install VLC 3 or pass --vlc /path/to/vlc')


def decode(rows, folder, vlc):
    # VideoLAN VLC supplies the MP3 decoder, downmixer and resampler.
    # Work in short independent playlists; outputs do not share any files.
    def decode_batch(batch):
        cmd = [vlc, '-I', 'dummy', '--no-media-library', '--no-video',
               '--no-auto-preparse', '--no-metadata-network-access',
               '--play-and-exit', '--aout', 'dummy']
        for row in batch:
            audio = folder / row['filename']
            target = audio.with_suffix('.wav')
            cmd.extend([str(audio), ':sout=#transcode{acodec=s16l,channels=1,samplerate=16000}'
                        + ':std{access=file,mux=wav,dst=' + str(target) + '}'])
        result = subprocess.run(cmd + ['vlc://quit'], capture_output=True, timeout=180)
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors='replace')[-1500:])

    batches = [rows[i:i + 12] for i in range(0, len(rows), 12)]
    with ThreadPoolExecutor(max_workers=3) as executor:
        for _ in executor.map(decode_batch, batches):
            pass


def mel_filters():
    # HTK scale; triangles on the linear Hz axis; no area normalisation.
    mel_top = 2595 * np.log10(1 + (RATE/2) / 700)
    edges = 700 * (10**(np.linspace(0, mel_top, BINS+2)/2595) - 1)
    low, mid, high = (v[:, None] for v in (edges[:-2], edges[1:-1], edges[2:]))
    freq = np.fft.rfftfreq(FFT, 1/RATE)
    bank = np.maximum(0, np.minimum((freq-low)/(mid-low), (high-freq)/(high-mid)))
    assert np.all(bank.sum(axis=1) > 0)
    return bank


def features(samples, bank):
    # Keep the complete decoded clip. Pad at the end only for the last window.
    count = 1 + max(0, (len(samples)-WINDOW+HOP-1)//HOP)
    padded = np.pad(samples, (0, (count-1)*HOP+WINDOW-len(samples)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[::HOP]
    hann = np.hanning(WINDOW+1)[:-1]  # periodic Hann, length 400
    # NumPy supplies the one-sided real FFT.
    power = abs(np.fft.rfft(frames*hann, n=FFT, axis=1))**2 / FFT
    return (10*np.log10(np.maximum(power @ bank.T, 1e-10))).astype('float32')


def measure(rows, folder):
    bank, feats = mel_filters(), {}
    for row in rows:
        with wave.open(str((folder/row['filename']).with_suffix('.wav'))) as wf:
            if (wf.getframerate(),wf.getnchannels(),wf.getsampwidth()) != (RATE,1,2):
                raise ValueError(f"Unexpected decoded format: {row['filename']}")
            pcm = wf.readframes(wf.getnframes())
        x = np.frombuffer(pcm, dtype='<i2').astype('float64')/32768
        if not len(x) or not np.any(x):
            raise ValueError(f"Empty or silent recording: {row['filename']}")
        f = features(x,bank)
        assert f.shape[1] == BINS and np.isfinite(f).all()
        feats[row['filename']] = f
        row.update(samples=len(x), seconds=len(x)/RATE, frames=len(f),
                   pcm_sha256=sha(pcm))
    return feats


def write_split(name, rows, features_by_name, mean, std, out):
    chosen = [row for row in rows if row['split'] == name]
    lengths = np.array([row['frames'] for row in chosen], dtype='int64')
    # Each row has T valid frames of 80 bands. Later positions are masked.
    sequences = np.zeros((len(chosen), int(lengths.max()), BINS), dtype='float32')
    pooled = np.empty((len(chosen), 2 * BINS), dtype='float32')
    for index, row in enumerate(chosen):
        row['row_index'] = index
        data = ((features_by_name[row['filename']] - mean) / std).astype('float32')
        sequences[index, :len(data)] = data
        # FFN input has 80 means followed by 80 maxima, taken before padding.
        pooled[index] = np.concatenate([data.mean(axis=0), data.max(axis=0)])
    mask = np.arange(sequences.shape[1])[None, :] >= lengths[:, None]
    np.savez_compressed(
        out / (name + '.npz'), pooled=pooled, sequences=sequences, lengths=lengths,
        padding_mask=mask, labels=np.array([row['label'] for row in chosen], dtype='int64'),
        filenames=np.array([row['filename'] for row in chosen]),
    )
    return dict(
        clips=len(chosen), valid_frames=int(lengths.sum()),
        min_frames=int(lengths.min()), max_frames=int(lengths.max()),
        pooled_shape=list(pooled.shape), sequence_shape=list(sequences.shape),
        class_counts=dict(sorted(Counter(row['word'] for row in chosen).items())),
    )


def run(dev, evaluation, out, vlc_path=None):
    from plot_examples import plot_examples
    out.mkdir(parents=True, exist_ok=True)
    vlc = find_vlc(vlc_path)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        rows = read_archive(dev, 'development', folder)
        rows.extend(read_archive(evaluation, 'evaluation', folder))
        speakers = sorted({row['speaker_id'] for row in rows if row['speaker_id']})
        if len(speakers) != 30:
            raise ValueError('Expected 30 distinct speaker IDs in the development archive')
        validation_speakers = set(np.random.default_rng(SEED).choice(speakers, 6, replace=False))
        for row in rows:
            if row['source'] == 'evaluation':
                row['split'] = 'test'
            elif row['speaker_id'] in validation_speakers:
                row['split'] = 'validation'
            else:
                row['split'] = 'train'
        decode(rows, folder, vlc)
        feats = measure(rows, folder)

    for key in ('mp3_sha256', 'pcm_sha256'):
        occupied = {}
        for row in rows:
            previous = occupied.setdefault(row[key], row['split'])
            if previous != row['split']:
                raise ValueError(f"Cross-split duplicate {key}: {row['filename']}")

    train_frames = np.concatenate([feats[r['filename']] for r in rows if r['split'] == 'train'])
    mean = train_frames.mean(axis=0, dtype='float64')
    std = np.maximum(train_frames.std(axis=0, dtype='float64'), 1e-6)
    np.savez(out / 'normalisation.npz', mean=mean, std=std)
    report = {s: write_split(s, rows, feats, mean, std, out)
              for s in ['train', 'validation', 'test']}
    with (out / 'manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / 'labels.json').write_text(json.dumps(WORDS, indent=2) + '\n')
    plot_examples(rows, feats, out / 'log_mel_examples.png')
    report.update(
        seed=SEED, validation_speakers=sorted(validation_speakers),
        train_speakers=sorted(set(speakers) - validation_speakers),
        dev_archive_sha256=sha(dev.read_bytes()), evaluation_archive_sha256=sha(evaluation.read_bytes()),
        total=len(rows), python=platform.python_version(), numpy=np.__version__,
        system=platform.platform(), zero_cross_split_encoded_or_pcm_duplicates=True,
    )
    (out / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    for name in ('train', 'validation', 'test'):
        print(f"{name}: pooled {report[name]['pooled_shape']}, sequence {report[name]['sequence_shape']}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dev', type=Path, required=True)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('prepared'))
    parser.add_argument('--vlc', help='Optional path to VLC 3 executable')
    args = parser.parse_args()
    run(args.dev, args.evaluation, args.out, args.vlc)
