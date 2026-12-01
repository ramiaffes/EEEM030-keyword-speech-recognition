# EEEM030 Coursework 2 · Group 3 · Feed-forward network (forward pass)

Covers **Section 2, steps 2–4** of the brief: an MLP written from scratch in NumPy, the same network as a
PyTorch `nn.Module`, and a worked numerical check that both give the same outputs. It builds directly on the
data-preparation hand-off and uses its 160-D pooled vectors.

## Run it

This folder sits next to `data_prep/` in the team repository and reads the prepared features from
`../data_prep/prepared` (a local `prepared/` copy beside this file also works).

```
EEEM030-keyword-speech-recognition/
├── data_prep/              data preparation (features in data_prep/prepared)
└── ffn_model/              this folder
    ├── ffn.py              shared module: NumpyFFN, TorchFFN, he_init, softmax, weight-copy helpers
    ├── ffn_forward.py      worked check, figures and initialisation study (plain script)
    ├── FFN_forward_pass.ipynb   the same code as a notebook
    ├── requirements.txt    exact package versions used
    └── outputs/            figures, results.json, ffn_init_seed30.npz
```

```sh
pip install -r ffn_model/requirements.txt    # or: pip install numpy matplotlib torch==2.6.0
cd ffn_model
python ffn_forward.py                        # close each figure window to continue
```

It runs in a few seconds on a CPU (results in the report: Python 3.10.11, NumPy 2.2.6, PyTorch 2.6.0+cpu,
Windows, seed 30). To refresh the notebook's saved outputs: `jupyter nbconvert --to notebook --execute --inplace FFN_forward_pass.ipynb`.

## The network

`160 → Linear 256 → ReLU → Linear 128 → ReLU → Linear 11 → softmax`, 75,531 parameters
(41,216 + 32,896 + 1,419). Weights are stored as (out, in), the `nn.Linear` layout, so NumPy and PyTorch
hold identical arrays. 11 outputs, one per word in Table 1 (the brief's "10 classes" line is from the digit
tutorial).

## Key results (outputs/results.json has every number)

| Check | Result |
|---|---|
| Worked example sp01a_w01_heed, all layers, float32 | max \|NumPy − PyTorch\| = 9.5e-7 (rounding level) |
| Same, float64 | max difference 1.3e-15 |
| One neuron by hand (explicit loop) | z1[0] = 0.9739756, matches both networks |
| All 451 recordings, weights NumPy → PyTorch and PyTorch → NumPy | max probability difference ≤ 1.8e-7, same predicted word 100% |
| Lecture column-vector form vs row-batch form | identical |
| Untrained loss, He init / He + output gain 0.1 / PyTorch default (10 seeds) | 3.02 ± 0.24 / 2.41 / 2.40 (ln 11 = 2.40) |
| Untrained validation accuracy | 10.6% (chance 9.1%) |

## For the training chapter (Section 3)

```python
from ffn import NumpyFFN, TorchFFN, he_init, numpy_to_torch
import numpy as np

params = dict(np.load('outputs/ffn_init_seed30.npz'))   # He init, output gain 0.1, seed 30
np_net = NumpyFFN(params)
P, cache = np_net.forward(X_batch)      # cache: H0, Z1, H1, Z2, H2, Z3, P  (everything backprop needs)
torch_net = numpy_to_torch(params, TorchFFN(dropout=0.0))   # identical starting weights
```

- Start both trainings from `ffn_init_seed30.npz` so the NumPy and PyTorch curves are comparable.
- `TorchFFN` returns logits. Use `nn.CrossEntropyLoss`, or `log_softmax` + NLL as the brief's hints suggest.
- Input note: the band-79 maximum input averages about 3.1 (other maxima about 1.2), because the top mel band
  is nearly empty in these MP3s. Standardising the 160 pooled inputs with training statistics is worth trying.

## Sources and attribution

- P. Jackson, *EEEM030 Group Assignment 2: Speech Recognition*, University of Surrey, 2026, §2.
- Data and pooled features: Group 3 data-preparation chapter and hand-off (cross-reference it in the report).
- Network structure and notation follow the EEEM030 lectures and Tutorials 1–2 (FFN 80→256→128→10 on FSDD).
- NumPy (arrays, random generator), PyTorch 2.6 (`nn.Linear`, `nn.ReLU`, `softmax`), Matplotlib (figures).
- He initialisation: K. He et al., "Delving Deep into Rectifiers", ICCV 2015.
- Generative AI (Claude) helped write and test the code and draft this README. Review the code, run it
  yourself, and describe your own contribution accurately in the report, following the module's AI policy.
