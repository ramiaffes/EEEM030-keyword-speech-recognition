"""Load a single training recording from the handoff and trace it through both inputs."""
import argparse
import json
from pathlib import Path

import numpy as np


def show(folder):
    words = json.loads((folder / 'labels.json').read_text())
    with np.load(folder / 'train.npz', allow_pickle=False) as data:
        index = 0
        label = int(data['labels'][index])
        length = int(data['lengths'][index])
        pooled = data['pooled'][index]
        sequence = data['sequences'][index, :length]
        print(f"Recording: {data['filenames'][index]}  |  target: {label} ({words[label]})")
        print(f"Full sequence: {length} frames x {sequence.shape[1]} mel bins")
        print(f"FFN vector: {len(pooled)} numbers = 80 time means + 80 time maxima")
        print(f"Band 0: mean {sequence[:, 0].mean():.4f}, maximum {sequence[:, 0].max():.4f}")
        print(f"The same values appear at pooled indices 0 and 80: {pooled[0]:.4f}, {pooled[80]:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?', default=Path('prepared'))
    show(parser.parse_args().folder)
