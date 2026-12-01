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
