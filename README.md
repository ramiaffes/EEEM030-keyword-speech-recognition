# EEEM030 keyword speech recognition

Group 3’s speech recognition coursework uses recordings of 11 isolated words to compare a feed-forward network with a Transformer.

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

Both notebooks use the prepared arrays in `data_prep/prepared` and the shared FFN implementation and seed-30 starting weights from `ffn_model/`. Open the notebooks in Google Colab and check the `ROOT` setting in the setup cell; it should point to the full coursework repository in Google Drive (the notebooks currently use `/content/drive/MyDrive/sspr_cw2`).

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

