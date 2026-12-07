# Task 5 - Transformer encoder

EEEM030 Coursework 2, Group 3  
Author: Rami Affes

Speech Transformer encoder for 11-class isolated-word (`hVd`) classification from 80-band log-mel spectrograms, plus the training script, Stage 1 architecture/normalisation ablations, Stage 2 10-seed augmentation ablations (VTLP and Mixup), matched MLP baseline, sequence-length benchmark, and 3-seed ensemble.

## Files
- `Task5_Transformer.ipynb`: main notebook that writes the scripts, runs the experiments, and generates the plots
- `model.py`: `SpeechTransformer` (Conv1d subsampling, sinusoidal positional encoding, post-LN encoder blocks, masked mean-pool) and `TorchMHA` wrapper (placeholder for the attention chapter's module)
- `train.py`: training/eval loop (AdamW, warmup + cosine schedule, SpecAugment, optional VTLP `--vtlp` and Mixup `--mixup`, early stopping on val loss, per-utterance normalisation `none`/`level`/`cmvn`, and `--top-db` / `--floor-aug` experiments)
- `compare_mlp.py`: matched `TorchFFN` baseline on 160-D pooled features using the same seeds, optimiser, schedule, and normalisation
- `bench_seqlen.py`: attention MACs and single-thread CPU latency for 0, 1, and 2 stride-2 conv layers
- `ensemble.py`: averages softmax outputs across the saved seed checkpoints in a run folder
- `runs/`: Stage 1 3-seed ablation outputs (`summary.json` per run; curves, confusion matrices, and attention weights per seed; `.pt` checkpoints excluded from git)
- `runs10/`: Stage 2 10-seed (seeds `30–39`) VTLP and Mixup ablation outputs (`base`, `vtlp15`, `mixup02`, `vtlp_mixup`; `.pt` checkpoints excluded from git)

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

# Stage 1: default model and example ablation (3 seeds)
python train.py --seeds 30 31 32 --out runs/main
python train.py --seeds 30 31 32 --subsample 0 --out runs/sub0

# Stage 2: 10-seed VTLP & Mixup ablation (seeds 30-39)
OMP_NUM_THREADS=1 python train.py --seeds 30 31 32 33 34 35 36 37 38 39 --out runs10/base
OMP_NUM_THREADS=1 python train.py --seeds 30 31 32 33 34 35 36 37 38 39 --vtlp 0.15 --out runs10/vtlp15
OMP_NUM_THREADS=1 python train.py --seeds 30 31 32 33 34 35 36 37 38 39 --mixup 0.2 --out runs10/mixup02
OMP_NUM_THREADS=1 python train.py --seeds 30 31 32 33 34 35 36 37 38 39 --vtlp 0.15 --mixup 0.2 --out runs10/vtlp_mixup

# MLP baseline, sequence-length benchmark, and 3-seed ensemble
python compare_mlp.py
python bench_seqlen.py
python ensemble.py runs/main
```

## Provisional results

### Stage 1: Transformer vs. matched MLP (3 seeds: 30–32)
| Model | Params | Validation % | Test % |
|---|---:|---:|---:|
| Transformer | 95,435 | 77.3 ± 0.0 | 51.5 ± 3.3 |
| MLP, same protocol | 75,531 | 65.7 ± 1.4 | 44.4 ± 3.9 |

### Stage 2: Augmentation ablation (10 seeds: 30–39, 95,435 params)
| Run | VTLP | Mixup | Validation % (range) | Test % (range) |
|---|---:|---:|---:|---:|
| `runs10/base` | 0.00 | 0.0 | 73.2 ± 3.8 (68.2–81.8) | 43.4 ± 5.8 (36.4–57.9) |
| `runs10/vtlp15` | 0.15 | 0.0 | 84.7 ± 1.7 (83.3–87.9) | 46.9 ± 6.3 (38.8–58.7) |
| `runs10/mixup02` | 0.00 | 0.2 | 77.7 ± 3.3 (72.7–84.8) | 47.3 ± 4.9 (38.8–53.7) |
| `runs10/vtlp_mixup` | 0.15 | 0.2 | 85.2 ± 2.9 (80.3–90.9) | 45.8 ± 3.3 (41.3–52.1) |

Mean ± std across seeds. Currently uses `nn.MultiheadAttention` via `TorchMHA` until Ziyun's attention module is plugged in. Full Stage 1 ablation results are in Section 8 of the notebook. Test accuracy drops relative to validation because the evaluation recordings have a real noise floor and lower overall level compared to the digital-silence floor in the development clips (see Section 10). Expanding from 3 to 10 seeds confirms high seed-to-seed variance under this domain shift; adding VTLP and Mixup lifts validation accuracy by up to +12.0 percentage points (`vtlp_mixup`, selected on validation) while cutting test standard deviation from 5.8% to 3.3% and raising the worst-seed test floor from 36.4% to 41.3%.

## Attribution
- Features, padding masks, and speaker-independent split: data-preparation chapter (Vedansh), `data_prep/`
- `TorchFFN` baseline: FFN chapter (Nyi Nyi), `ffn_model/ffn.py` (used unchanged)
- Multi-head attention: placeholder (`TorchMHA`) to be swapped with the attention chapter's module (Ziyun)

## Sources
- Vaswani et al., "Attention Is All You Need", NeurIPS 2017
- Park et al., "SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition", Interspeech 2019
- Jaitly & Hinton, "Vocal Tract Length Perturbation (VTLP) Improves Speech Recognition", ICML Workshop on Deep Learning for Audio, Speech and Language Processing, 2013
- Zhang et al., "mixup: Beyond Empirical Risk Minimization", ICLR 2018
- PyTorch, NumPy, Matplotlib
