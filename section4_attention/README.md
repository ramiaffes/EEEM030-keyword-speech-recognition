# EEEM030 CW2, Part 4: Attention Mechanism

Code for Part 4 of the group assignment: scaled dot-product attention and
multi-head self-attention written from scratch (NumPy and plain PyTorch tensors),
a worked toy example with verification, attention visualisations on the group's
prepared `hVd` log-mel sequences, and an experiment for the `sqrt(d_k)` scaling
discussion question.

## Setup (Windows, macOS or Linux)

```bash
pip install -r requirements.txt
```
Tested on CPU (no GPU required).

## Files and how they map to the brief

| Brief item | File | Output |
|---|---|---|
| 4.1 Scaled dot-product attention from scratch | `attention.py`: `scaled_dot_product_attention` (NumPy), `scaled_dot_product_attention_torch` | |
| 4.2 Multi-head attention | `attention.py`: `MultiHeadAttentionNP`, `MultiHeadSelfAttention` | |
| 4.3 Self-attention on mel frames, attention maps | `attention_visualisation.py` | `fig_A_*`, `fig_B_*`, `metrics.json`, `run_log.txt` |
| 4.4 Worked 4–8 frame example, verified | `worked_example.py` | `worked_example.txt`, `fig_worked_example.png` |
| Discussion: why `sqrt(d_k)` | `sqrt_dk_experiment.py` | `fig_sqrt_dk.png`, `sqrt_dk_table.txt` |
| Standalone feature extraction fallback | `features.py` (used only when running on raw `.wav` files; main runs use Part 2's `data_prep/prepared/`) | |
| Stand-in synthetic generator (pipeline test only) | `synth_hvd.py` | `synthetic_hvd/` |

## Run

```bash
python worked_example.py
python sqrt_dk_experiment.py
python attention_visualisation.py --prepared-dir ../data_prep/prepared --ablation
```

Passing `--prepared-dir ../data_prep/prepared` loads Part 2's speaker-independent
`train` / `validation` / `test` splits (`train.npz`, `validation.npz`, `test.npz`,
`normalisation.npz`, `labels.json`) directly.

To run on raw `.wav` recordings instead, pass `--data-dir PATH_TO_WAVS --speaker-regex "REGEX"`.
`--synthetic` is retained for offline pipeline testing only and prefixes outputs with
`synthetic_`.

Useful options: `--d-model 64 --heads 4 --epochs 80 --patience 12 --seed 30 --pos-enc`
and `--show heed had hoard "who'd"` to choose which test words are plotted.

## Conventions shared with the rest of the team

* **Labels:** 0..10 in the order of Table 1 (`heed`, `hid`, `head`, `had`, `hard`,
  `hud`, `hod`, `hoard`, `hood`, `who'd`, `heard`).
* **Features:** `(T, 80)` log-mel spectrograms standardised per mel bin using
  training-set statistics only (from Part 2, `data_prep/prepared/`).
* **Padding:** Batches are zero-padded to the longest utterance and carry a
  boolean `key_mask` of shape `(B, T)` (`True` for valid frames). Masked keys
  receive weight `0.0`.
* **Part 5 integration:** `MultiHeadSelfAttention(d_model, n_heads)` returns
  `(out, weights)` with `weights` of shape `(B, h, T, T)`, and is used unchanged
  inside Part 5's `SpeechTransformer` (`transformer/model.py` via `CustomMHA`,
  verified to `< 1e-5` max diff against `nn.MultiheadAttention`).

## Reproducibility

Seeds are fixed for Python, NumPy, and PyTorch (`--seed`, `--ablation-seeds`).
`outputs/metrics.json` records library versions, platform, arguments, split sizes,
attention-mass statistics, and per-run results; `outputs/run_log.txt` records the
complete console summary.

## Third-party code

No third-party attention implementation is used inside the models.
`torch.nn.MultiheadAttention` and `torch.nn.functional.scaled_dot_product_attention`
are called only in `worked_example.py` as independent numerical references.
`librosa` is used only in `features.py` when extracting features from raw `.wav` files.
