# EEEM030 Coursework 2 – Part 3: Feed-Forward Network Backpropagation

This folder contains the implementation and experiments for Part 3 of the EEEM030 keyword speech-recognition coursework. It builds on the feed-forward network (FFN) defined in the repository's `ffn_model/` folder and uses the prepared speech features from `data_prep/`.

## 1. Project structure and dependencies

`ffn_backprop` is intended to sit in the **root of the full coursework repository**, alongside `ffn_model/` and `data_prep/`:

```text
EEEM030-keyword-speech-recognition/
├── data_prep/
│   └── prepared/
│       ├── train.npz
│       ├── validation.npz
│       ├── test.npz
│       └── labels.json
├── ffn_model/
│   ├── ffn.py
│   └── outputs/
│       └── ffn_init_seed30.npz
└── ffn_backprop/
    ├── README.md
    ├── backprop_numpy.py
    ├── ffn_back_prop.ipynb
    ├── Part3_Experiments.ipynb
    ├── outputs/
    └── experiment_outputs/
```

The notebooks reuse two files from the existing repository:

- `ffn_model/ffn.py` – network classes, activation functions and NumPy/PyTorch weight-conversion helpers.
- `ffn_model/outputs/ffn_init_seed30.npz` – the shared initial weights used to make the training comparisons consistent.

The prepared train, validation and test arrays are read from `data_prep/prepared/`. These files are not duplicated in this folder.

## 2. Network and data

The model uses the repository's FFN architecture:

```text
160 input features → 256 hidden units → 128 hidden units → 11 output classes
```

The network has **75,531 trainable parameters**. Each recording is represented by 160 pooled Log-Mel features. The prepared data contains 264 training examples, 66 validation examples and 121 test examples.

## 3. Files in this folder

| File or folder | Purpose |
|---|---|
| `backprop_numpy.py` | NumPy implementation of mean cross-entropy loss, the gradient with respect to the output logits, and the backward pass for all three layers' weights and biases. |
| `ffn_back_prop.ipynb` | Works through the forward pass, loss calculation, manual NumPy gradients, numerical gradient checking, and baseline NumPy and PyTorch training runs. |
| `Part3_Experiments.ipynb` | Runs seven PyTorch training experiments to compare optimisation and regularisation choices. |
| `outputs/` | Baseline training curves, confusion matrices, training history and saved NumPy/PyTorch model weights. |
| `experiment_outputs/` | Experiment comparison tables, plots, the selected-model confusion matrix and saved model checkpoints. |

### Manual NumPy backpropagation

`backprop_numpy.py` implements the mean cross-entropy objective and its gradient with respect to the output logits. The `backward()` function then propagates this gradient through the two ReLU hidden layers and calculates gradients for `W1`, `b1`, `W2`, `b2`, `W3` and `b3`.

The first notebook checks the analytical gradients against finite-difference numerical gradients for a representative parameter in each tensor. In the saved run, the relative errors were between approximately `1.24e-09` and `1.60e-11` for the six parameter tensors, providing a numerical check of the implementation.

### PyTorch experiments

`Part3_Experiments.ipynb` compares these seven configurations:

1. SGD with a fixed learning rate
2. SGD with a `ReduceLROnPlateau` learning-rate scheduler
3. Adam
4. SGD with weight decay
5. SGD with dropout
6. SGD with SpecAugment
7. A combined run using weight decay, dropout and SpecAugment

For SpecAugment, masking is applied to the training Log-Mel sequences before the 160 pooled features are recomputed. Validation and test examples remain unaugmented. Each experiment starts from the same seed-30 initial weights, and model selection is based on validation loss. The test set is used for the final comparison.

## 4. Running the notebooks in Google Colab

The notebooks were prepared for Google Colab. First, make sure the complete repository is in Google Drive and has the folder structure shown above. The project directory can have any name, but it must contain `data_prep/`, `ffn_model/` and `ffn_backprop/` as sibling folders.

1. Open `ffn_back_prop.ipynb` in Google Colab.
2. In its path-setup cell, set `ROOT` to the location of your repository in Google Drive. For example:

   ```python
   ROOT = Path('/content/drive/MyDrive/sspr_cw2')
   ```

   Change `sspr_cw2` if your Drive folder has a different name.
3. Run the notebook cells from top to bottom. The setup cell mounts Google Drive, checks for the prepared data and initial weights, adds `ffn_model/` to the Python import path, and sets `ffn_backprop/` as the working directory.
4. Open `Part3_Experiments.ipynb` and run its cells from top to bottom. Check its project-root setting as well if you have stored the repository in a different Drive location.

The notebooks expect the shared `ffn.py`, initial weights and prepared data to be present. Running only this folder without the rest of the repository will therefore not work.

For a local Python environment, the main third-party packages used by the notebooks are NumPy, Matplotlib, pandas, PyTorch and scikit-learn. For example:

```bash
pip install numpy matplotlib pandas torch scikit-learn
```

## 5. Results from the saved runs

### Baseline training notebook

The saved `ffn_back_prop.ipynb` run reports the following held-out test results:

| Model | Test loss | Test accuracy |
|---|---:|---:|
| NumPy SGD with manual backpropagation | 1.7313 | 33.06% |
| PyTorch SGD | 1.6668 | 40.50% |

The NumPy run's best validation loss was `1.0054` at epoch 78, with a validation accuracy of `65.15%`.

### Seven PyTorch experiments

The table below is taken from `experiment_outputs/final_test_comparison.csv`. The model selected by the notebook is the one with the lowest validation loss (`Dropout`); the test accuracy column is reported for comparison and is **not** used to select the model.

| Experiment | Best validation loss | Test accuracy |
|---|---:|---:|
| Dropout (selected by validation loss) | 0.9843 | 35.54% |
| SGD, fixed learning rate | 0.9966 | 40.50% |
| Weight decay | 0.9971 | 40.50% |
| Adam | 1.0354 | 32.23% |
| SGD with scheduler | 1.0409 | 36.36% |
| SpecAugment | 1.0514 | 30.58% |
| Combined | 1.0678 | 28.10% |

These values describe the saved notebook runs. Re-running training may produce different timings or results depending on the software environment and hardware.

## 6. Output files

The main saved outputs are:

- `outputs/numpy_training_curves.png`
- `outputs/pytorch_training_curves.png`
- `outputs/baseline_confusion_matrices.png`
- `outputs/ffn_numpy_best.npz` and `outputs/ffn_torch_best.npz`
- `experiment_outputs/validation_experiment_results.csv`
- `experiment_outputs/final_test_comparison.csv`
- `experiment_outputs/report_comparison_table.csv`
- `experiment_outputs/validation_curves_all_experiments.png`
- `experiment_outputs/generalisation_gaps.png`
- `experiment_outputs/selected_model_confusion_matrix.png`
- `experiment_outputs/checkpoints/` – the saved checkpoint for each experiment

The CSV files contain the numerical results used for the comparison; the PNG files provide the corresponding visualisations.

## 7. Reproducibility notes

The notebooks use seed `30` for the shared initialisation and controlled experiment setup. The baseline training notebook uses a batch size of 16, up to 100 epochs and early stopping based on validation loss. The experiment notebook also uses the same starting weights and selects checkpoints using validation loss.

The saved `.npz` files contain model parameter arrays. They can be loaded with NumPy using `np.load(..., allow_pickle=False)`.
