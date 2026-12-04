# EEEM030 Coursework – Part 3: FFN Backpropagation and Experiments

This folder contains the implementation and evaluation for Part 3 of the EEEM030 keyword speech-recognition coursework. It covers a manual feed-forward network (FFN) backpropagation implementation in NumPy, a PyTorch baseline, and seven PyTorch experiments comparing optimisation and regularisation strategies.


## Results at a glance

| Run | Validation result | Test loss | Test accuracy |
|---|---:|---:|---:|
| NumPy manual backpropagation baseline | Best validation loss: **1.0054** | 1.7313 | **33.06%** |
| PyTorch baseline | — | 1.6668 | **40.50%** |
| Dropout experiment (selected by validation loss) | Best validation loss: **0.9843** | 1.6786 | 35.54% |
| SGD, fixed learning rate | Best validation loss: 0.9966 | 1.6668 | **40.50%** |
| SGD with weight decay | Best validation loss: 0.9971 | 1.6673 | **40.50%** |
| SGD with learning-rate scheduler | Best validation loss: 1.0409 | 1.6478 | 36.36% |
| Adam | Best validation loss: 1.0354 | 2.6967 | 32.23% |
| SpecAugment | Best validation loss: 1.0514 | 1.6880 | 30.58% |
| Combined regularisation | Best validation loss: 1.0678 | 1.7482 | 28.10% |

**How to read these results:** the experiment notebook selected its checkpoint using validation loss, so the Dropout run was selected because it had the lowest validation loss (0.9843). The test results are reported separately for comparison; they were not used to select that checkpoint. Fixed SGD and weight decay obtained the highest test accuracy in this saved run (40.50%).

## 1. Project structure and dependencies

`ffn_backprop/` is intended to sit in the root of the full coursework repository, alongside `ffn_model/` and `data_prep/`:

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
    ├── .gitignore
    ├── backprop_numpy.py
    ├── ffn_back_prop.ipynb
    ├── Part3_Experiments.ipynb
    ├── outputs/
    └── experiment_outputs/
```

The notebooks reuse files from the rest of the repository:

- `ffn_model/ffn.py` provides the FFN classes, activation functions and NumPy/PyTorch weight-conversion helpers.
- `ffn_model/outputs/ffn_init_seed30.npz` provides the shared initial weights used for the training comparisons.
- `data_prep/prepared/` provides the prepared train, validation and test arrays and label mapping.

These shared files are not duplicated in this folder. The complete repository is required to run the notebooks.

## 2. Network and data

The network architecture is:

```text
160 input features → 256 hidden units → 128 hidden units → 11 output classes
```

It contains **75,531 trainable parameters**. The pooled input has 160 Log-Mel features per recording. The saved data split contains:

| Split | Number of recordings |
|---|---:|
| Training | 264 |
| Validation | 66 |
| Test | 121 |
| **Total** | **451** |

The 11 output classes are: `heed`, `hid`, `head`, `had`, `hard`, `hud`, `hod`, `hoard`, `hood`, `whod` and `heard`.

## 3. Implementation

### Manual NumPy backpropagation

`backprop_numpy.py` implements the mean cross-entropy objective, the gradient with respect to the output logits, and the backward pass through the two ReLU hidden layers. It calculates gradients for all six parameter tensors: `W1`, `b1`, `W2`, `b2`, `W3` and `b3`.

The `ffn_back_prop.ipynb` notebook checks the analytical gradients against finite-difference numerical gradients. In the saved run, the relative errors were:

| Parameter tensor | Relative error |
|---|---:|
| `W1` | 2.55 × 10⁻¹⁰ |
| `b1` | 1.18 × 10⁻⁹ |
| `W2` | 1.60 × 10⁻¹¹ |
| `b2` | 1.24 × 10⁻⁹ |
| `W3` | 4.39 × 10⁻¹¹ |
| `b3` | 5.92 × 10⁻¹¹ |

The notebook also reports that all calculated gradients were finite. These small relative errors indicate that the analytical gradients closely matched the numerical checks for the tested parameters.

### PyTorch experiments

`Part3_Experiments.ipynb` compares seven configurations, starting from the same seed-30 initial weights:

1. SGD with a fixed learning rate (`0.01`)
2. SGD with a `ReduceLROnPlateau` learning-rate scheduler
3. Adam (`0.001`)
4. SGD with weight decay (`0.0001`)
5. SGD with dropout (`0.2`)
6. SGD with SpecAugment
7. A combined run using weight decay, dropout and SpecAugment

For SpecAugment, masking is applied to the training Log-Mel sequences before the pooled 160-feature inputs are recomputed. Validation and test examples remain unaugmented. The notebook selects the checkpoint with the lowest validation loss.

## 4. Baseline results and figures

The baseline notebook reports the following held-out test performance:

| Model | Test loss | Test accuracy |
|---|---:|---:|
| NumPy FFN with manual backpropagation | 1.7313 | 33.06% |
| PyTorch FFN | 1.6668 | 40.50% |

The NumPy run reached its lowest validation loss of **1.0054** at epoch **78**, with validation accuracy of **65.15%**.

### NumPy training history

The plot shows training and validation loss decreasing over training. The dashed line marks the best validation-loss epoch (78).

![NumPy training and validation loss and accuracy](outputs/numpy_training_curves.png)

### PyTorch baseline training history

![PyTorch baseline training and validation loss and accuracy](outputs/pytorch_training_curves.png)

### Baseline test confusion matrices

The confusion matrices compare the NumPy and PyTorch baseline predictions across the 11 keyword classes.

![NumPy and PyTorch baseline test confusion matrices](outputs/baseline_confusion_matrices.png)

## 5. Experiment results

The following results are taken from `experiment_outputs/validation_experiment_results.csv` and `experiment_outputs/final_test_comparison.csv`.

| Experiment | Best epoch | Best validation loss | Validation accuracy | Test loss | Test accuracy |
|---|---:|---:|---:|---:|---:|
| Dropout | 95 | **0.9843** | 65.15% | 1.6786 | 35.54% |
| SGD, fixed learning rate | 73 | 0.9966 | 65.15% | 1.6668 | **40.50%** |
| Weight decay | 73 | 0.9971 | 65.15% | 1.6673 | **40.50%** |
| Adam | 19 | 1.0354 | 62.12% | 2.6967 | 32.23% |
| SGD with scheduler | 76 | 1.0409 | **66.67%** | **1.6478** | 36.36% |
| SpecAugment | 73 | 1.0514 | 65.15% | 1.6880 | 30.58% |
| Combined | 99 | 1.0678 | 63.64% | 1.7482 | 28.10% |

All seven models have 75,531 parameters. Training times recorded in the saved run ranged from approximately 0.95 to 6.56 seconds on the CPU runtime used by the notebook; these timings depend on the execution environment.

### Validation curves across experiments

These plots show how validation loss and validation accuracy changed during training for each of the seven configurations.

![Validation loss and validation accuracy for all experiments](experiment_outputs/validation_curves_all_experiments.png)

### Generalisation gaps

The following plot compares training and validation loss and accuracy gaps at each experiment's selected epoch. A smaller gap does not necessarily mean a higher test accuracy, so it should be read alongside the result table rather than as a standalone ranking.

![Training-validation generalisation gaps](experiment_outputs/generalisation_gaps.png)

### Selected model: Dropout

Dropout was selected because it achieved the lowest validation loss (0.9843). Its test accuracy in this run was 35.54%. The confusion matrix below shows the selected Dropout model's test predictions. For example, the model correctly classified all 11 `hoard` examples, while `heard` was frequently predicted as `hoard`.

![Selected Dropout model test confusion matrix](experiment_outputs/selected_model_confusion_matrix.png)

## 6. Files and saved outputs

| Path | Contents |
|---|---|
| `backprop_numpy.py` | NumPy loss, output-gradient and manual backward-pass implementation |
| `ffn_back_prop.ipynb` | Forward pass, loss, gradient checking, and NumPy/PyTorch baseline training and evaluation |
| `Part3_Experiments.ipynb` | Seven PyTorch optimisation and regularisation experiments |
| `outputs/numpy_training_curves.png` | NumPy training and validation curves |
| `outputs/pytorch_training_curves.png` | PyTorch baseline training and validation curves |
| `outputs/baseline_confusion_matrices.png` | Baseline NumPy and PyTorch confusion matrices |
| `outputs/ffn_numpy_best.npz` | Saved NumPy baseline parameters |
| `outputs/ffn_torch_best.npz` | Saved PyTorch baseline parameters |
| `outputs/torch_training_history.npz` | Saved PyTorch training history |
| `experiment_outputs/validation_experiment_results.csv` | Validation metrics for all seven experiments |
| `experiment_outputs/final_test_comparison.csv` | Final test metrics for all seven experiments |
| `experiment_outputs/report_comparison_table.csv` | Combined baseline and experiment comparison |
| `experiment_outputs/validation_curves_all_experiments.png` | Validation curves for the seven experiments |
| `experiment_outputs/generalisation_gaps.png` | Training-validation loss and accuracy gaps |
| `experiment_outputs/selected_model_confusion_matrix.png` | Test confusion matrix for the selected Dropout run |
| `experiment_outputs/checkpoints/` | Saved checkpoint for each experiment |

## 7. Running the notebooks in Google Colab

The notebooks were prepared for Google Colab. Put the complete coursework repository in Google Drive, keeping `data_prep/`, `ffn_model/` and `ffn_backprop/` as sibling folders.

1. Open `ffn_back_prop.ipynb` in Google Colab.
2. In its path-setup cell, set `ROOT` to the location of the repository in Google Drive. For example:

   ```python
   ROOT = Path('/content/drive/MyDrive/sspr_cw2')
   ```

   Replace `sspr_cw2` if your Drive folder has a different name.
3. Run the notebook cells from top to bottom. The setup cell mounts Google Drive, checks for the prepared data and initial weights, adds `ffn_model/` to the Python import path, and sets `ffn_backprop/` as the working directory.
4. Open `Part3_Experiments.ipynb`, check its project-root setting if needed, and run its cells from top to bottom.

The notebooks expect the shared `ffn.py`, initial weights and prepared data to be present. Running this folder by itself, without the rest of the repository, will not work.

For a local Python environment, the main third-party packages used by the notebooks are NumPy, Matplotlib, pandas, PyTorch and scikit-learn. Install them with:

```bash
pip install numpy matplotlib pandas torch scikit-learn
```

## 8. Reproducibility notes

The notebooks use seed `30` for the shared initialisation and controlled experiment setup. The baseline training notebook uses a batch size of 16, up to 100 epochs and early stopping based on validation loss. The experiment notebook starts each configuration from the same initial weights and saves the checkpoint with the best validation loss.

The saved `.npz` files contain model parameter arrays and can be loaded with NumPy using `np.load(path, allow_pickle=False)`.

The numerical results in this README describe the saved notebook outputs. Re-running the notebooks may produce different timings or small metric differences depending on the software versions, hardware and execution environment.
