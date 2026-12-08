# EEEM030 CW2, Part 4: Attention Mechanism

Code for Part 4 of the group assignment: scaled dot-product attention and
multi-head attention written from scratch (NumPy and plain PyTorch tensors),
a worked toy example with verification, attention visualisations on log-mel
sequences, and an experiment for the sqrt(d_k) discussion question.

## Setup (Windows, macOS or Linux)

```
pip install numpy scipy matplotlib librosa soundfile torch
```
Tested with Python 3.13, NumPy 2.5, PyTorch 2.15 (CPU only, no GPU needed).

## Files and how they map to the brief

| Brief item | File | Output |
|---|---|---|
| 4.1 scaled dot-product attention from scratch | `attention.py`: `scaled_dot_product_attention` (NumPy), `scaled_dot_product_attention_torch` | |
| 4.2 multi-head attention | `attention.py`: `MultiHeadAttentionNP`, `MultiHeadSelfAttention` | |
| 4.3 self-attention on mel frames, attention maps | `attention_visualisation.py` | `fig_A_*`, `fig_B_*`, `metrics.json`, `run_log.txt` |
| 4.4 worked 4-8 frame example, verified | `worked_example.py` | `worked_example.txt`, `fig_worked_example.png` |
| Discussion: why sqrt(d_k) | `sqrt_dk_experiment.py` | `fig_sqrt_dk.png`, `sqrt_dk_table.txt` |
| Feature extraction (80 mels, 25 ms / 10 ms) | `features.py` (replace with the Part 2 owner's code if the team prefers, and cite it) | |
| Stand-in data for testing only | `synth_hvd.py` | `synthetic_hvd/` |

## Run

```
python worked_example.py
python sqrt_dk_experiment.py
python attention_visualisation.py --data-dir PATH_TO_DEV_DATA --speaker-regex "REGEX" --ablation
```
`--speaker-regex` takes a regular expression with one capture group that pulls
the speaker id out of a filename (for example `"spk(\d+)"`). It gives a
speaker-independent train/val/test split. Without it the split is a stratified
random split and a warning is printed.

`python attention_visualisation.py --synthetic --ablation` runs the whole
pipeline on synthetic stand-in tokens. Figures from that run carry the label
"SYNTHETIC STAND-IN DATA" and are for debugging only, not for the report.

Useful options: `--d-model 64 --heads 4 --epochs 80 --patience 12 --seed 0 --pos-enc`
and `--show heed had hoard "who'd"` to choose which words are plotted.

## Conventions shared with the rest of the team

* Labels: 0..10 in the order of Table 1 (heed, hid, head, had, hard, hud, hod,
  hoard, hood, who'd, heard). The output layer has 11 classes. The brief's
  "10 classes" and "digit" wording comes from the FSDD digits task.
* Features per utterance: `(T, 80)` natural-log mel power, standardised per mel
  bin with training-set statistics.
* Padding: batches are zero-padded to the longest utterance and carry a
  boolean `key_mask` of shape `(B, T)`, True for real frames. Masked keys get
  weight exactly 0.
* `MultiHeadSelfAttention(d_model, n_heads)` returns `(out, weights)`, with
  `weights` of shape `(B, h, T, T)`, so Part 5 can reuse it inside the encoder
  block and still plot attention maps.

## Reproducibility

Seeds are set for Python, NumPy and PyTorch (`--seed`, default 0).
`metrics.json` records library versions, platform, all arguments, split sizes
and per-run results.

## Third-party code

No third-party implementation is used inside the models. `torch.nn.MultiheadAttention`
and `torch.nn.functional.scaled_dot_product_attention` are called only in
`worked_example.py`, as independent references for checking our numbers.
librosa is used for the mel filterbank and STFT.
