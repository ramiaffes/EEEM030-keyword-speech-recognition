# Task 5 - Transformer Encoder

EEEM030 Coursework 2, Group 3  
Author: Rami Affes

Speech Transformer encoder for 11-class isolated-word (`hVd`) classification from 80-band log-mel spectrograms. Integrates Part 4's from-scratch `MultiHeadSelfAttention` (`section4_attention/attention.py`) via `CustomMHA`, alongside Stage 1 architecture and normalisation ablations, Stage 2 10-seed VTLP and Mixup ablations, a matched `TorchFFN` baseline, a sequence-length compute benchmark, and a 3-seed ensemble.

## Files
- `Task5_Transformer.ipynb`: main notebook covering script generation, `CustomMHA` vs. `TorchMHA` verification, experiment execution, and figure generation
- `model.py`: `SpeechTransformer` (`ConvSubsampling`, `SinusoidalPositionalEncoding`, post-LN `EncoderBlock`, masked mean pooling), `CustomMHA` adapter wrapping `section4_attention/attention.py`, and `TorchMHA` verification reference
- `train.py`: training and evaluation pipeline (AdamW, warmup + cosine schedule, SpecAugment, optional VTLP `--vtlp` and Mixup `--mixup`, validation-loss early stopping, per-utterance normalisation `none`/`level`/`cmvn`, and `--top-db` / `--floor-aug` controls)
- `compare_mlp.py`: matched `TorchFFN` baseline on 160-D pooled features under the same seeds, optimiser, schedule, and normalisation
- `bench_seqlen.py`: attention MACs and single-thread CPU latency for 0, 1, and 2 stride-2 convolutional layers
- `ensemble.py`: softmax-probability ensemble across saved seed checkpoints
- `visualise_embeddings.py`: projects the SpeechTransformer's 64-D pooled embeddings (and Part 3's 128-D FFN penultimate layer from `../ffn_backprop/experiment_outputs/checkpoints/Combined_best.npz`) into 2D PCA and t-SNE (`--seed 30`), saving `runs/embeddings_transformer.png`, `runs/embeddings_ffn_vs_transformer.png`, and `runs/embeddings_summary.json`
- `runs/`: Stage 1 3-seed ablation outputs (`summary.json` per run; curves, confusion matrices, and attention maps per seed; `.pt` checkpoints excluded from git)
- `runs10/`: Stage 2 10-seed (seeds `30–39`) VTLP and Mixup ablation outputs (`base`, `vtlp15`, `mixup02`, `vtlp_mixup`; `.pt` checkpoints excluded from git)

Uses `data_prep/prepared/` (Part 2), `ffn_model/ffn.py` (Part 3), and `section4_attention/attention.py` (Part 4) from the group repository.

## Default Configuration
- Model (95,435 trainable parameters): `(B, T, 80)` -> 2x stride-2 `Conv1d` + ReLU `(B, T/4, 64)` -> sinusoidal positional encoding -> 2 post-LN encoder blocks (`d_model=64`, 4 heads, `d_ff=128`, dropout `0.1`, `CustomMHA`) -> masked mean pooling -> `Linear(64, 11)`
- Training: AdamW (`lr=1e-3`, weight decay `1e-2`), 5-epoch linear warmup + cosine decay, gradient clipping `1.0`, SpecAugment, per-utterance level normalisation, early stopping (patience 30) on validation loss
- Model selection uses validation loss only; the held-out test set is evaluated once per selected checkpoint

## Running the Scripts
When running outside the notebook with local copies of `data/`, `ffn.py`, and `attention.py` (otherwise defaults to `../data_prep/prepared`, `../ffn_model`, and `../section4_attention`):

```bash
export EEEM030_DATA=./data
export EEEM030_FFN=.
export EEEM030_ATTN=.

# Stage 1: default model and example ablation (3 seeds)
python train.py --seeds 30 31 32 --out runs/main
python train.py --seeds 30 31 32 --subsample 0 --out runs/sub0

# Stage 2: 10-seed augmentation ablations
python train.py --seeds 30 31 32 33 34 35 36 37 38 39 --out runs10/base
python train.py --seeds 30 31 32 33 34 35 36 37 38 39 --vtlp 0.15 --mixup 0.2 --out runs10/vtlp_mixup

# MLP baseline, sequence-length benchmark, and 3-seed ensemble
python compare_mlp.py
python bench_seqlen.py
python ensemble.py runs/main
python visualise_embeddings.py --seed 30
```


> **Note:** Model checkpoints (`*.pt`) are excluded via `.gitignore`. Run `train.py --seeds 30 31 32 --out runs/main` before `ensemble.py runs/main`, and `train.py --seeds 30 --vtlp 0.15 --mixup 0.2 --out runs10/vtlp_mixup` (or pass `--ckpt`) before `visualise_embeddings.py`.

## Verification
Numerical equivalence between `CustomMHA` and `TorchMHA` (`nn.MultiheadAttention`) was verified under copied weights (`max |diff| < 1e-5` on valid frames, `0.0` attention weight on padded keys, identical parameter count of 95,435, and finite gradients across all parameters).

## Final Results (`CustomMHA`)

### Stage 1: Architecture, Normalisation, and Baseline Ablations (3 seeds: 30–32)
| Run | Configuration | Params | Validation % | Test % |
|---|---|---:|---:|---:|
| `runs/main` | Transformer (`CustomMHA`, default) | 95,435 | 73.2 ± 5.8 | 48.8 ± 5.5 |
| `runs/sub1` | Subsampling: 1× stride-2 conv | 83,083 | 77.3 ± 0.0 | 47.4 ± 3.7 |
| `runs/sub0` | Subsampling: 0 conv (linear projection) | 72,843 | 70.7 ± 6.2 | 49.0 ± 4.7 |
| `runs/nospec` | Without SpecAugment | 95,435 | 70.2 ± 6.3 | 56.7 ± 5.6 |
| `runs/layers1` | 1 encoder layer | 61,963 | 73.2 ± 5.0 | 48.5 ± 3.4 |
| `runs/global` | Global normalisation (`utt-norm=none`) | 95,435 | 75.8 ± 2.1 | 49.0 ± 6.5 |
| `runs/cmvn` | Per-utterance CMVN (`utt-norm=cmvn`) | 95,435 | 64.1 ± 7.5 | 42.4 ± 6.8 |
| `runs/topdb80` | Silence floor `top_db=80` | 95,435 | 77.8 ± 4.7 | 47.4 ± 4.5 |
| `runs/topdb80_aug` | Silence floor `top_db=80` + floor aug | 95,435 | 75.3 ± 1.9 | 53.2 ± 1.7 |
| `runs/mlp_level` | MLP baseline (`TorchFFN`, level norm) | 75,531 | 65.7 ± 1.4 | 44.4 ± 3.9 |
| `runs/mlp_none` | MLP baseline (`TorchFFN`, global norm) | 75,531 | 67.7 ± 0.7 | 37.7 ± 6.9 |
| `runs/main` (ensemble) | Transformer (`CustomMHA`, 3-seed ensemble) | 3 × 95,435 | 75.8 | 55.4 |

### Stage 2: Augmentation Ablation (10 seeds: 30–39)
| Run | VTLP | Mixup | Validation % (range) | Test % (range) | Paired *p* vs. `base` |
|---|---:|---:|---:|---:|---|
| `runs10/base` | 0.00 | 0.0 | 73.3 ± 5.1 (65.2–81.8) | 44.7 ± 5.7 (33.9–54.5) | — |
| `runs10/vtlp15` | 0.15 | 0.0 | 83.0 ± 1.6 (80.3–84.8) | 42.5 ± 4.9 (31.4–49.6) | val 0.0006 / test 0.3830 |
| `runs10/mixup02` | 0.00 | 0.2 | 78.2 ± 3.3 (72.7–83.3) | 48.0 ± 5.3 (38.8–58.7) | val 0.0120 / test 0.0615 |
| `runs10/vtlp_mixup` | 0.15 | 0.2 | 83.8 ± 2.1 (80.3–86.4) | 44.1 ± 3.8 (38.8–50.4) | val 0.0003 / test 0.7499 |

Values report mean ± std across seeds. Test accuracy drops relative to validation because the evaluation recordings contain a real acoustic noise floor and lower overall level compared to the digital-silence floor in the development clips (see Section 10).

## Attribution
- Features, padding masks, and speaker-independent split: Part 2 (`data_prep/`, Vedansh)
- `TorchFFN` baseline: Part 3 (`ffn_model/ffn.py`, Nyi Nyi, used unchanged)
- Multi-head self-attention: Part 4 (`section4_attention/attention.py`, Ziyun, used unchanged via `CustomMHA`)

## References
- Vaswani et al., "Attention Is All You Need", NeurIPS 2017
- Park et al., "SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition", Interspeech 2019
- Jaitly & Hinton, "Vocal Tract Length Perturbation (VTLP) Improves Speech Recognition", ICML Workshop on Deep Learning for Audio, Speech and Language Processing, 2013
- Zhang et al., "mixup: Beyond Empirical Risk Minimization", ICLR 2018
- PyTorch, NumPy, Matplotlib, SciPy
