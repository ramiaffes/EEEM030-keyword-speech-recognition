"""Independently check the delivered feature arrays against the manifest and brief."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


def check(condition, message):
    if not condition:
        raise ValueError(message)


def validate(folder):
    with (folder / 'manifest.csv').open(encoding='utf-8', newline='') as manifest:
        rows = list(csv.DictReader(manifest))
    words = json.loads((folder / 'labels.json').read_text())
    check(len(words) == len(set(words)) == 11, 'Expected 11 unique labels')
    counts = {'train': 24, 'validation': 6, 'test': 11}
    speakers = {}
    seen_hashes = {'mp3_sha256': set(), 'pcm_sha256': set()}
    check(len(rows) == 451, 'Unexpected number of manifest entries')
    check(len({r['filename'] for r in rows}) == len(rows), 'Duplicate filename')
    for split, per_class in counts.items():
        items = sorted((r for r in rows if r['split'] == split), key=lambda r: int(r['row_index']))
        source = 'evaluation' if split == 'test' else 'development'
        check(all(r['source'] == source for r in items), f'Incorrect source for {split}')
        check(Counter(r['word'] for r in items) == {w: per_class for w in words},
              f'Unbalanced classes in {split}')
        check([int(r['row_index']) for r in items] == list(range(len(items))), 'Incorrect row indices')
        for key, previous in seen_hashes.items():
            current = {r[key] for r in items}
            check(previous.isdisjoint(current), f'Across-split duplicate in {key}')
            previous.update(current)
        speakers[split] = {r['speaker_id'] for r in items if r['speaker_id']}
        if split != 'test':
            pairs = {(r['speaker_id'], r['word']) for r in items}
            check(len(speakers[split]) == per_class and len(pairs) == len(items),
                  f'Incorrect per-speaker coverage in {split}')
        with np.load(folder / f'{split}.npz', allow_pickle=False) as data:
            seq, pool = data['sequences'], data['pooled']
            lengths, mask, labels = data['lengths'], data['padding_mask'], data['labels']
            n = len(items)
            check(lengths.shape == (n,) and (lengths > 0).all(), 'Invalid lengths')
            check(seq.shape == (n, lengths.max(), 80) and pool.shape == (n, 160),
                  f'Unexpected {split} feature shape')
            check(seq.dtype == pool.dtype == np.float32 and labels.dtype == np.int64,
                  'Feature or label dtype mismatch')
            check(np.array_equal(data['filenames'], [r['filename'] for r in items]), 'Filename mismatch')
            check(np.array_equal(labels, [words.index(r['word']) for r in items]), 'Label mismatch')
            check(np.array_equal(labels, [int(r['label']) for r in items]), 'Manifest label mismatch')
            check(np.array_equal(lengths, [int(r['frames']) for r in items]), 'Frame count mismatch')
            expected_mask = np.arange(seq.shape[1])[None, :] >= lengths[:, None]
            check(mask.dtype == np.bool_ and np.array_equal(mask, expected_mask), 'Mask mismatch')
            check((seq[mask] == 0).all() and np.isfinite(seq).all(), 'Invalid feature values')
            for i, length in enumerate(lengths):
                valid = seq[i, :length]
                np.testing.assert_allclose(pool[i, :80], valid.mean(axis=0), atol=1e-6)
                np.testing.assert_allclose(pool[i, 80:], valid.max(axis=0), atol=1e-6)
            if split == 'train':
                valid = seq[~mask].astype('float64')
                np.testing.assert_allclose(valid.mean(axis=0), 0, atol=1e-6)
                np.testing.assert_allclose(valid.std(axis=0), 1, atol=1e-6)
            print(f'{split:10} {n:3} clips  |  pooled {pool.shape}  |  sequences {seq.shape}')
    check(speakers['train'].isdisjoint(speakers['validation']), 'Development speaker leakage')
    print('Passed: label coverage, source and speaker splits, exact recording overlap, '
          'array alignment, padding, pooling and training normalisation.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?', default=Path('prepared'))
    validate(parser.parse_args().folder)
