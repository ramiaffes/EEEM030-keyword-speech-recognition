# Task 5 - Transformer encoder

EEEM030 Coursework 2, Group 3  
Author: Rami Affes

Speech Transformer encoder for 11-class isolated-word (`hVd`) classification from 80-band log-mel spectrograms, plus the training script, ablations, matched MLP baseline, sequence-length benchmark, and 3-seed ensemble.

## Files
- `Task5_Transformer.ipynb`: main notebook that writes the scripts, runs all experiments, and generates the plots
- `model.py`: `SpeechTransformer` (Conv1d subsampling, sinusoidal positional encoding, post-LN encoder blocks, masked mean-pool) and `TorchMHA` wrapper (placeholder for the attention chapter's module)
- `train.py`: training/eval loop (AdamW, warmup + cosine schedule, SpecAugment, early stopping on val loss, per-utterance normalisation `none`/`level`/`cmvn`, and `--top-db` / `--floor-aug` experiments)
- `compare_mlp.py`: matched `TorchFFN` baseline on 160-D pooled features using the same seeds, optimiser, schedule, and normalisation
- `bench_seqlen.py`: attention MACs and single-thread CPU latency for 0, 1, and 2 stride-2 conv layers
- `ensemble.py`: averages softmax outputs across the saved seed checkpoints in a run folder
- `runs/`: saved outputs (`summary.json` per run; curves, confusion matrices, and attention weights per seed)

Uses `ffn_model/ffn.py` (Nyi Nyi) and `data_prep/prepared/` (Vedansh) from the group repo.

## Default setup
- Model: `(B, T, 80)` -> 2x stride-2 `Conv1d` + ReLU `(B, T/4, 64)` -> sinusoidal positional encoding -> 2 post-LN encoder blocks (`d_model=64`, 4 heads, `d_ff=128`, dropout `0.1`) -> masked mean-pool -> `Linear(64, 11)`
- Training: AdamW (`lr=1e-3`, weight decay `1e-2`), 5-epoch warmup + cosine decay, grad clip `1.0`, SpecAugment, per-utterance level normalisation, early stopping (patience 30) on validation loss
- Model selection uses validation loss only; the test set is evaluated once with the selected checkpoint

## Running the scripts
If running outside the notebook with local copies of `data/` and `ffn.py` (otherwise defaults to `../data_prep/prepared` and `../ffn_model`):

```bash
export EEEM030_DATA=./data
export EEEM030_FFN=.

# Default model (3 seeds)
python train.py --seeds 30 31 32 --out runs/main

# Example ablation (no conv subsampling)
python train.py --seeds 30 31 32 --subsample 0 --out runs/sub0

# MLP baseline, sequence-length benchmark, and 3-seed ensemble
python compare_mlp.py
python bench_seqlen.py
python ensemble.py runs/main
```

## Provisional results
| Model | Params | Validation % | Test % |
|---|---:|---:|---:|
| Transformer | 95,435 | 77.3 ± 0.0 | 51.5 ± 3.3 |
| MLP, same protocol | 75,531 | 65.7 ± 1.4 | 44.4 ± 3.9 |

Mean ± std across seeds 30, 31, and 32. Currently uses `nn.MultiheadAttention` until Ziyun's attention module is plugged in. Full ablation results are in Section 8 of the notebook. Test accuracy drops relative to validation because the evaluation recordings have a real noise floor and lower overall level compared to the digital-silence floor in the development clips (see Section 10).

## Attribution
- Features, padding masks, and speaker-independent split: data-preparation chapter (Vedansh), `data_prep/`
- `TorchFFN` baseline: FFN chapter (Nyi Nyi), `ffn_model/ffn.py` (used unchanged)
- Multi-head attention: placeholder to be swapped with the attention chapter's module (Ziyun)

## Sources
- Vaswani et al., "Attention Is All You Need", NeurIPS 2017
- Park et al., "SpecAugment", Interspeech 2019
- PyTorch, NumPy, Matplotlib
