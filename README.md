# EEEM030 keyword speech recognition

Group 3’s speech recognition coursework uses recordings of 11 isolated words to compare a feed-forward network with a Transformer.

## Setup

Install the shared Python dependencies from the repository root (Python ≥ 3.11):

```sh
pip install -r requirements.txt
```

Individual folders may also include chapter-specific environment notes or snapshots. Rebuilding features from the raw MP3 archives in `data_prep/` additionally requires the VideoLAN VLC executable.

## Data preparation

The [data preparation folder](data_prep/) contains the feature extraction and validation scripts, the prepared model inputs and an editable chapter draft. The [data preparation guide](data_prep/README.md) explains how to load the arrays and reproduce them from the two module archives.

Run these commands from the repository root.

```sh
cd data_prep
python validate.py prepared
python inspect_example.py
```

The saved arrays require NumPy. Use the 264 training clips to fit models, the 66 validation clips for model selection, and the 121 evaluation clips for final testing.


## Feed-forward network (forward pass)

The [FFN folder](ffn_model) contains the NumPy-from-scratch and PyTorch versions of the
160 → 256 → 128 → 11 network, and a worked numerical check that both give the same output
(brief Section 2, steps 2–4). It reads the features from `data_prep/prepared`.

```sh
cd ffn_model
python ffn_forward.py
```

`ffn_model/ffn.py` is the shared module for the training chapter, and
`ffn_model/outputs/ffn_init_seed30.npz` holds the common starting weights.


## Feed-forward network (backpropagation and experiments)

The [FFN backpropagation folder](ffn_backprop/) contains the manual NumPy backward pass, a PyTorch baseline, and seven PyTorch training experiments for the same 160 → 256 → 128 → 11 network. The [backpropagation notebook](ffn_backprop/ffn_back_prop.ipynb) checks the analytical gradients against finite-difference estimates and compares the NumPy and PyTorch baselines. The [experiments notebook](ffn_backprop/Part3_Experiments.ipynb) compares fixed and scheduled SGD, Adam, weight decay, dropout, SpecAugment, and a combined configuration.

Both notebooks use the prepared arrays in `data_prep/prepared` and the shared FFN implementation and seed-30 starting weights from `ffn_model/`. 

The saved test results are:

| Model / experiment | Best validation loss | Test accuracy |
|---|---:|---:|
| NumPy manual-backpropagation baseline | 1.0054 | 33.06% |
| PyTorch baseline | — | 40.50% |
| Dropout | **0.9843** | 35.54% |
| Fixed-learning-rate SGD | 0.9966 | **40.50%** |
| SGD with weight decay | 0.9971 | **40.50%** |
| SGD with learning-rate scheduler | 1.0409 | 36.36% |
| Adam | 1.0354 | 32.23% |
| SpecAugment | 1.0514 | 30.58% |
| Combined regularisation | 1.0678 | 28.10% |


The validation curves for all seven experiments are shown below. The [detailed backpropagation README](ffn_backprop/README.md) includes the gradient-check results, baseline training plots, confusion matrices, full experiment comparison, and saved-output descriptions.

![Validation loss and accuracy across the seven experiments](ffn_backprop/experiment_outputs/validation_curves_all_experiments.png)



## Attention mechanism

The [attention folder](section4_attention/) contains from-scratch NumPy and PyTorch implementations of scaled dot-product attention and multi-head self-attention (`attention.py`), a worked 4-8 frame numerical check (`worked_example.py`), a $\sqrt{d_k}$ scaling experiment (`sqrt_dk_experiment.py`), and attention visualisations on the prepared `hVd` log-mel sequences (`attention_visualisation.py`). See the [attention README](section4_attention/README.md) for full details and outputs.

```sh
cd section4_attention
pip install -r requirements.txt
python worked_example.py
python sqrt_dk_experiment.py
python attention_visualisation.py --ablation
```

The attention probe uses the speaker-independent splits in `data_prep/prepared` (264 train / 66 validation / 121 test) and saves all figures and `metrics.json` to `section4_attention/outputs/`.


## Transformer encoder

The [Transformer folder](transformer/) contains the `SpeechTransformer` encoder (`model.py`), training and ablation pipeline (`train.py`), matched `TorchFFN` baseline (`compare_mlp.py`), sequence-length benchmark (`bench_seqlen.py`), 3-seed ensemble (`ensemble.py`), and embedding visualisations (`visualise_embeddings.py`), all driven from [Task5_Transformer.ipynb](transformer/Task5_Transformer.ipynb). It integrates `data_prep/prepared/`, `ffn_model/ffn.py`, and `section4_attention/attention.py` via `CustomMHA`.

```sh
cd transformer
python train.py --seeds 30 31 32 --out runs/main
python train.py --seeds 30 31 32 33 34 35 36 37 38 39 --out runs10/base
```

Key results (validation-selected checkpoints, 121 test clips):

| Model | Seeds | Params | Val. acc. (%) | Test acc. (%) |
|---|---:|---:|---:|---:|
| SpeechTransformer (main) | 30–32 | 95,435 | 73.2 ± 5.8 | 48.8 ± 5.5 |
| SpeechTransformer, no SpecAugment | 30–32 | 95,435 | 70.2 ± 6.3 | 56.7 ± 5.6 |
| SpeechTransformer, 3-seed ensemble | 30–32 | 3 × 95,435 | 75.8 | 55.4 |
| Matched TorchFFN baseline (level norm) | 30–32 | 75,531 | 65.7 ± 1.4 | 44.4 ± 3.9 |

Stage 1 3-seed architecture/normalisation ablations are saved in `transformer/runs/` and Stage 2 10-seed (seeds 30-39) VTLP and Mixup ablations are saved in `transformer/runs10/`. See the [Transformer README](transformer/README.md) for the full configuration, commands, and results.
