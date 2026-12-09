"""
Ensembles the best checkpoints across all seeds in a run folder by averaging their
softmax probabilities (uses the default SpeechTransformer settings and level norm).

Usage:
    python ensemble.py runs/main   # saves runs/main/ensemble.json
"""
import json
import sys
from pathlib import Path

import torch

from model import SpeechTransformer
from train import DATA, load_split, trim, utterance_norm

HERE = Path(__file__).resolve().parent
# Default to runs/main if no run directory is passed on the command line
run = Path(sys.argv[1] if len(sys.argv) > 1 else HERE / 'runs' / 'main')

# Load validation and test splits with the same level normalisation as train.py
data = [load_split(DATA, s) for s in ('validation', 'test')]
data = [(utterance_norm(X, L, 'level'), L, y) for X, L, y in data]

ckpts = sorted(run.glob('seed*/best.pt'))
assert ckpts, f'No seed*/best.pt checkpoints found in {run}; run train.py first.'
result = {'seeds': [c.parent.name for c in ckpts]}

for name, (X, L, y) in zip(('val', 'test'), data):
    p = 0
    for c in ckpts:
        m = SpeechTransformer()
        m.load_state_dict(torch.load(c, map_location='cpu', weights_only=True))
        m.eval()
        with torch.no_grad():
            # Summing softmax probabilities gives the same argmax as averaging
            p = p + torch.softmax(m(trim(X, L), L), 1)
    result[f'{name}_acc'] = (p.argmax(1) == y).float().mean().item()

with open(run / 'ensemble.json', 'w') as f:
    json.dump(result, f, indent=1)
print(f"{len(ckpts)}-model ensemble: val {result['val_acc']:.3f}  test {result['test_acc']:.3f}")
