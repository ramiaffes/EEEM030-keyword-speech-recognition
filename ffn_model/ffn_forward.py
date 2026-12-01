# %% [markdown]
# # EEEM030 · Coursework 2 · Group 3
# ## Feed-forward network: NumPy from scratch, PyTorch `nn.Module`, and a worked numerical check
#
# This notebook covers **Section 2, steps 2–4** of the brief:
#
# | Brief step | What this notebook does | Section |
# |---|---|---|
# | 2 · MLP from scratch with NumPy, ≥2 ReLU hidden layers, softmax output, forward pass only | `NumpyFFN` in `ffn.py` | §3 |
# | 3 · Same architecture in PyTorch (`nn.Module`) | `TorchFFN` in `ffn.py` | §4 |
# | 4 · Worked numerical check: one pooled vector through both, outputs must match | layer-by-layer comparison | §5–§6 |
# | Deliverable: shape diagrams and dimension-counting comments | architecture figure, shape table, comments in `ffn.py` | §2–§3 |
#
# **Input.** The 160-D pooled vectors from the data-preparation chapter (`prepared/*.npz`, key `pooled`):
# 80 per-band time means followed by 80 per-band time maxima of the standardised log-mel spectrogram.
#
# **Output.** 11 classes, one per word in Table 1. The brief's "softmax for 10 classes" line is left over
# from the spoken-digit tutorial; both archives contain 11 words, as the data-preparation chapter notes.
#
# **Notation** (lectures, column vectors): $h^{(0)}=x$, $z^{(l)}=W^{(l)}h^{(l-1)}+b^{(l)}$,
# $h^{(l)}=\mathrm{ReLU}(z^{(l)})$ for $l=1,2$, logits $z^{(3)}=W^{(3)}h^{(2)}+b^{(3)}$, $p=\mathrm{softmax}(z^{(3)})$.

# %% [markdown]
# ## 1 · Setup and environment
#
# Seed 30 is the team seed (also used for the speaker split). The environment is printed so the report can
# state it exactly.

# %%
import json
import platform
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import torch
from torch import nn

from ffn import DIMS, NumpyFFN, TorchFFN, he_init, log_softmax, numpy_to_torch, softmax, torch_to_numpy

SEED = 30
# The data-preparation hand-off: in the team repo it is data_prep/prepared, next to this ffn_model folder;
# a local copy placed beside this file also works.
DATA_DIR = next((p for p in [Path('prepared'), Path('../data_prep/prepared'), Path('data_prep/prepared')]
                 if (p / 'train.npz').exists()), None)
if DATA_DIR is None:
    raise FileNotFoundError('Cannot find the prepared data. Expected ../data_prep/prepared (team repo) '
                            'or ./prepared. Run this script from inside the ffn_model folder.')
print('Data folder:', DATA_DIR.resolve())
OUT_DIR = Path('outputs')
OUT_DIR.mkdir(exist_ok=True)

torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
plt.rcParams.update({'figure.dpi': 110, 'font.size': 9})
np.set_printoptions(precision=4, suppress=True, linewidth=110)

env = {'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
       'matplotlib': matplotlib.__version__, 'platform': platform.platform(), 'seed': SEED}
for k, v in env.items():
    print(f'{k:>10}: {v}')

# %% [markdown]
# ## 2 · The input: pooled vectors from the data-preparation chapter

# %%
WORDS = json.loads((DATA_DIR / 'labels.json').read_text())


def load_split(name):
    with np.load(DATA_DIR / f'{name}.npz', allow_pickle=False) as d:
        return d['pooled'], d['labels'], d['filenames']


X_train, y_train, f_train = load_split('train')
X_val, y_val, f_val = load_split('validation')
X_test, y_test, f_test = load_split('test')
for name, X, y in [('train', X_train, y_train), ('validation', X_val, y_val), ('test', X_test, y_test)]:
    print(f'{name:>10}: X {X.shape} {X.dtype}, y {y.shape} {y.dtype}, classes {np.bincount(y).tolist()}')
print('Words (label index -> word):', dict(enumerate(WORDS)))

# %% [markdown]
# The worked example uses the same recording as the data-preparation chapter, **sp01a_w01_heed.mp3**
# (training row 0, label 0 = "heed"), so the two chapters can cross-reference the same numbers
# (pooled values 0.4825 at index 0 and 1.3970 at index 80).

# %%
EX = 0
x_ex, y_ex = X_train[EX], int(y_train[EX])
print(f'Example: {f_train[EX]}, label {y_ex} ("{WORDS[y_ex]}"), vector length {x_ex.size}')
print(f'x[0] = {x_ex[0]:.4f} (band 0 mean),  x[80] = {x_ex[80]:.4f} (band 0 max)')

fig, ax = plt.subplots(figsize=(7.5, 2.6), layout='constrained')
bands = np.arange(80)
ax.plot(bands, x_ex[:80], 'o-', ms=2.5, lw=1, label='time mean (inputs 0–79)', color='#2f5d8a')
ax.plot(bands, x_ex[80:], 's-', ms=2.5, lw=1, label='time maximum (inputs 80–159)', color='#c0504d')
ax.axhline(0, color='grey', lw=0.6)
ax.set(xlabel='Mel band', ylabel='Standardised log-mel power',
       title=f'The 160 FFN inputs for {f_train[EX]} ("{WORDS[y_ex]}")')
ax.legend(loc='upper right')
fig.savefig(OUT_DIR / 'fig_input_vector.png', bbox_inches='tight')
plt.show()

# %% [markdown]
# **Note on band 79** (the last point of each curve). The top mel band sits at the edge of the 8 kHz
# bandwidth, where the MP3 recordings carry almost no energy (training mean about −93 dB against about
# −55 dB for bands 74–77). Standardising such a quiet band stretches its rare bursts, so the band-79 *maximum*
# input averages about 3.1 over the training set while the other maxima sit near 1–1.7. This is a property of
# the data, not an error, and it does not affect the forward-pass check. It is worth considering when training
# (Section 3), for example by standardising the 160 pooled inputs with training-set statistics.

# %%
band79 = X_train[:, 159]
print(f'Band-79 maximum input over training clips: mean {band79.mean():.2f}, sd {band79.std():.2f}; '
      f'other maxima (inputs 80-158): mean {X_train[:, 80:159].mean():.2f}')

# %% [markdown]
# ## 3 · Architecture, shapes and parameter count
#
# **160 → 256 → 128 → 11**: two ReLU hidden layers (the brief asks for at least two) and a softmax output.
# The hidden sizes follow the tutorial network (256, 128), and the input and output sizes are set by the data.
#
# | Layer | Weight $W^{(l)}$ | Bias $b^{(l)}$ | Parameters |
# |---|---|---|---|
# | 1 · Linear + ReLU | (256, 160) | (256,) | 160·256 + 256 = 41,216 |
# | 2 · Linear + ReLU | (128, 256) | (128,) | 256·128 + 128 = 32,896 |
# | 3 · Linear (logits) + softmax | (11, 128) | (11,) | 128·11 + 11 = 1,419 |
# | **Total** | | | **75,531** |

# %%
def count_parameters(dims):
    return [n_in * n_out + n_out for n_in, n_out in zip(dims[:-1], dims[1:])]


per_layer = count_parameters(DIMS)
print('Parameters per layer:', per_layer, ' total:', sum(per_layer))
assert sum(per_layer) == 75_531

fig, ax = plt.subplots(figsize=(9.2, 2.9), layout='constrained')
ax.set(xlim=(-0.3, 12.3), ylim=(-0.4, 2.6)); ax.axis('off')
boxes = [('Input x', '(B, 160)', 'pooled log-mel'),
         ('Linear 1 + ReLU', '(B, 256)', f'W1 (256,160), b1\n{per_layer[0]:,} params'),
         ('Linear 2 + ReLU', '(B, 128)', f'W2 (128,256), b2\n{per_layer[1]:,} params'),
         ('Linear 3', '(B, 11) logits', f'W3 (11,128), b3\n{per_layer[2]:,} params'),
         ('Softmax', '(B, 11) probs', 'rows sum to 1')]
for i, (title, shape, note) in enumerate(boxes):
    x0 = 2.5 * i
    ax.add_patch(FancyBboxPatch((x0, 1.25), 1.9, 1.2, boxstyle='round,pad=0.05',
                                facecolor='#edf3fa', edgecolor='#2f5d8a', lw=0.8))
    ax.text(x0 + 0.95, 2.1, title, ha='center', va='center', fontsize=9, weight='bold', color='#17324d')
    ax.text(x0 + 0.95, 1.6, shape, ha='center', va='center', fontsize=8.5, color='#17324d')
    ax.text(x0 + 0.95, 0.8, note, ha='center', va='center', fontsize=7.5, color='#555555')
    if i < len(boxes) - 1:
        ax.annotate('', xy=(x0 + 2.45, 1.85), xytext=(x0 + 1.98, 1.85),
                    arrowprops=dict(arrowstyle='->', color='#2f5d8a', lw=1))
ax.text(6.0, -0.2, f'B = batch size.  Total trainable parameters: {sum(per_layer):,}', ha='center', fontsize=8.5)
fig.savefig(OUT_DIR / 'fig_ffn_architecture.png', bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 4 · NumPy forward pass (brief step 2)
#
# `NumpyFFN.forward` (see `ffn.py`) processes a batch stored as rows, $Z^{(l)}=H^{(l-1)}W^{(l)\top}+b^{(l)}$,
# and keeps every intermediate array in a cache so the backpropagation chapter can reuse it. The softmax
# subtracts each row's maximum logit before `exp` so large logits cannot overflow.
#
# Weights use He initialisation, $W^{(l)}\sim\mathcal N(0,\,2/n_\text{in})$, $b^{(l)}=0$ (seed 30).
# Dimension counting for the whole training set (B = 264):

# %%
np_params = he_init(DIMS, seed=SEED)
np_net = NumpyFFN(np_params)
P_train, cache = np_net.forward(X_train)
print(f'NumpyFFN dims {np_net.dims}, parameters {np_net.n_parameters():,}')
for key in ['H0', 'Z1', 'H1', 'Z2', 'H2', 'Z3', 'P']:
    print(f'  {key:>2}: {str(cache[key].shape):>11} {cache[key].dtype}')
print('Every probability row sums to 1:', np.allclose(P_train.sum(axis=1), 1.0))

# %% [markdown]
# ## 5 · PyTorch `nn.Module` (brief step 3)
#
# `TorchFFN` stacks three `nn.Linear` layers with `nn.ReLU` in between, and returns logits (softmax is applied
# separately, or folded into the loss when training). `nn.Linear` stores the weight as (out, in) and computes
# $xW^\top+b$, exactly the NumPy layout, so the parameters can be copied one-to-one.

# %%
torch_net = TorchFFN(DIMS)
numpy_to_torch(np_params, torch_net)              # identical weights in both networks
torch_net.eval()
print(torch_net)
for name, p in torch_net.named_parameters():
    print(f'  {name:<15} {str(tuple(p.shape)):>11}')
print(f'TorchFFN parameters: {torch_net.n_parameters():,} (NumPy: {np_net.n_parameters():,})')
assert torch_net.n_parameters() == np_net.n_parameters() == 75_531

# %% [markdown]
# ## 6 · Worked numerical check (brief step 4)
#
# One pooled vector, sp01a_w01_heed, through both networks. Each layer's output is compared directly.
# Float32 is what both networks use in practice; the same check in float64 shows the differences are pure
# rounding.
#
# ### 6.1 · One neuron by hand
# Before comparing whole layers, the first hidden unit is computed with an explicit loop,
# $z^{(1)}_0=b^{(1)}_0+\sum_{k=0}^{159}W^{(1)}_{0k}x_k$, in float64.

# %%
_, ex_cache = np_net.forward(x_ex[None, :])
manual = float(np_params['b1'][0])
for k in range(160):
    manual += float(np_params['W1'][0, k]) * float(x_ex[k])
print(f'z1[0] by hand (loop, float64): {manual:.7f}')
print(f'z1[0] NumpyFFN (float32)     : {ex_cache["Z1"][0, 0]:.7f}')
with torch.no_grad():
    print(f'z1[0] TorchFFN (float32)     : {torch_net.linear1(torch.from_numpy(x_ex[None, :]))[0, 0].item():.7f}')
print(f'h1[0] = ReLU(z1[0]) = {max(manual, 0.0):.7f}')

# %% [markdown]
# ### 6.2 · Layer by layer, NumPy vs PyTorch

# %%
def torch_layers(model, x):
    """Run TorchFFN one layer at a time to expose the same intermediates as the NumPy cache."""
    with torch.no_grad():
        z1 = model.linear1(x); h1 = model.relu(z1)
        z2 = model.linear2(h1); h2 = model.relu(z2)
        z3 = model.linear3(h2)
        assert torch.equal(z3, model(x)), 'layer-by-layer run must equal forward()'
        return {'Z1': z1, 'H1': h1, 'Z2': z2, 'H2': h2, 'Z3': z3, 'P': torch.softmax(z3, dim=1)}


def compare(np_cache, t_out, label):
    rows = []
    for key in ['Z1', 'H1', 'Z2', 'H2', 'Z3', 'P']:
        a, b = np_cache[key], t_out[key].numpy()
        rows.append((key, a.shape, float(np.abs(a - b).max()), float(np.abs(a).max())))
    print(f'{label}:  quantity, shape, max |NumPy - PyTorch|, max |value|')
    for key, shape, diff, scale in rows:
        print(f'   {key:>2} {str(shape):>9}   {diff:.2e}   {scale:8.4f}')
    return {k: d for k, _, d, _ in rows}


t_ex = torch_layers(torch_net, torch.from_numpy(x_ex[None, :]))
diff32 = compare(ex_cache, t_ex, 'float32')

# float64 copy of the same weights and input
params64 = {k: v.astype(np.float64) for k, v in np_params.items()}
_, ex_cache64 = NumpyFFN(params64).forward(x_ex[None, :].astype(np.float64))
torch_net64 = numpy_to_torch(params64, TorchFFN(DIMS, dtype=torch.float64)).eval()
t_ex64 = torch_layers(torch_net64, torch.from_numpy(x_ex[None, :].astype(np.float64)))
diff64 = compare(ex_cache64, t_ex64, 'float64')

for key in diff32:
    np.testing.assert_allclose(ex_cache[key], t_ex[key].numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(ex_cache64[key], t_ex64[key].numpy(), rtol=1e-12, atol=1e-12)
print('\nPASSED: all layers agree (float32: rtol 1e-5, atol 1e-6; float64: 1e-12).')
active1, active2 = int((ex_cache['H1'] > 0).sum()), int((ex_cache['H2'] > 0).sum())
print(f'Active ReLU units for this recording: layer 1 {active1}/256, layer 2 {active2}/128')

# %% [markdown]
# ### 6.3 · The output for every word

# %%
p_np = ex_cache['P'][0]
p_t = t_ex['P'][0].numpy()
z_np = ex_cache['Z3'][0]
print(f'{"k":>2} {"word":>6} {"logit z3":>10} {"p NumPy":>10} {"p PyTorch":>10} {"|diff|":>9}')
for k, w in enumerate(WORDS):
    print(f'{k:>2} {w:>6} {z_np[k]:>10.4f} {p_np[k]:>10.6f} {p_t[k]:>10.6f} {abs(p_np[k] - p_t[k]):>9.1e}')
print(f'Sum of probabilities: NumPy {p_np.sum():.7f}, PyTorch {p_t.sum():.7f}')
print(f'Predicted word: NumPy "{WORDS[p_np.argmax()]}", PyTorch "{WORDS[p_t.argmax()]}", true "{WORDS[y_ex]}"')

col_p, _ = np_net.forward_column(x_ex.reshape(-1, 1))
print(f'Column-vector form (lecture notation) vs row-batch form: max |diff| = '
      f'{np.abs(col_p[:, 0] - p_np).max():.1e}')

fig, axes = plt.subplots(1, 2, figsize=(10, 3), layout='constrained', gridspec_kw={'width_ratios': [1.6, 1]})
k = np.arange(len(WORDS)); w = 0.38
axes[0].bar(k - w / 2, p_np, w, label='NumPy', color='#2f5d8a')
axes[0].bar(k + w / 2, p_t, w, label='PyTorch', color='#e39b3b')
axes[0].axhline(1 / len(WORDS), color='grey', lw=0.8, ls='--', label='uniform 1/11')
axes[0].set_xticks(k, WORDS, rotation=45)
axes[0].set(ylabel='Probability', title=f'Untrained network output for {f_train[EX]}')
axes[0].legend(fontsize=8)
keys = list(diff32)
floor = 1e-18                                    # an exact match (0.0) cannot be drawn on a log scale
axes[1].semilogy(keys, np.maximum(list(diff32.values()), floor), 'o-', label='float32', color='#2f5d8a')
axes[1].semilogy(keys, np.maximum(list(diff64.values()), floor), 's-', label='float64', color='#c0504d')
axes[1].axhline(np.finfo(np.float32).eps, color='#2f5d8a', lw=0.6, ls=':')
axes[1].axhline(np.finfo(np.float64).eps, color='#c0504d', lw=0.6, ls=':')
axes[1].set(ylabel='max |NumPy − PyTorch|', title='Difference at each layer (dotted: machine epsilon)',
            ylim=(floor / 3, 1e-3))
axes[1].legend(fontsize=8)
fig.savefig(OUT_DIR / 'fig_worked_check.png', bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 7 · The same check on every recording, and in the other direction
#
# A single vector could agree by luck, so all 451 recordings (train, validation, test) go through both
# networks. The weights are also copied the other way: a `TorchFFN` with PyTorch's own default
# initialisation is read into `NumpyFFN`.

# %%
X_all = np.concatenate([X_train, X_val, X_test])


def full_check(np_model, t_model, X, label):
    P_np, c = np_model.forward(X)
    with torch.no_grad():
        logits_t = t_model(torch.from_numpy(X))
        P_t = torch.softmax(logits_t, dim=1).numpy()
        logP_t = torch.log_softmax(logits_t, dim=1).numpy()
    d_logit = np.abs(c['Z3'] - logits_t.numpy()).max()
    d_prob = np.abs(P_np - P_t).max()
    d_logp = np.abs(log_softmax(c['Z3']) - logP_t).max()
    same = (P_np.argmax(1) == P_t.argmax(1)).mean()
    print(f'{label}: {len(X)} recordings | max |diff| logits {d_logit:.1e}, probabilities {d_prob:.1e}, '
          f'log-probabilities {d_logp:.1e} | same predicted word {same:.0%}')
    np.testing.assert_allclose(P_np, P_t, rtol=1e-5, atol=1e-6)
    return dict(logits=float(d_logit), probs=float(d_prob), log_probs=float(d_logp), argmax_agree=float(same))


check_np_to_t = full_check(np_net, torch_net, X_all, 'NumPy weights -> PyTorch')

torch.manual_seed(SEED)
torch_default = TorchFFN(DIMS).eval()
np_from_torch = NumpyFFN(torch_to_numpy(torch_default))
check_t_to_np = full_check(np_from_torch, torch_default, X_all, 'PyTorch weights -> NumPy')

# %% [markdown]
# ## 8 · Sanity checks on the untrained network
#
# **Softmax stability.** Adding a constant to every logit must not change the probabilities. The naive
# formula $e^{z_k}/\sum_j e^{z_j}$ overflows to `inf/inf = nan` for large logits; the stable version does not.

# %%
z = z_np.astype(np.float64)
with np.errstate(over='ignore', invalid='ignore'):
    naive = np.exp(z + 1000) / np.exp(z + 1000).sum()
print('naive softmax(z + 1000):', naive[:4], '...')
print('stable softmax(z + 1000) equals softmax(z):', np.allclose(softmax(z + 1000), softmax(z)))

# %% [markdown]
# **What should an untrained network predict?** With no training it knows nothing, so a sensible starting
# point is near-uniform probabilities: cross-entropy close to $\ln 11 = 2.398$ and accuracy near chance
# ($1/11 = 9.1\%$). The table compares three initialisations over 10 seeds on the training set.

# %%
def init_stats(params, X, y):
    P, c = NumpyFFN(params).forward(X)
    return {'loss': float(-np.log(P[np.arange(len(y)), y]).mean()),
            'max_prob': float(P.max(axis=1).mean()),
            'logit_std': float(c['Z3'].std()),
            'active_1': float((c['H1'] > 0).mean()),
            'active_2': float((c['H2'] > 0).mean())}


schemes = {}
for s in range(10):
    torch.manual_seed(s)
    for name, params in [('He', he_init(DIMS, seed=s)),
                         ('He, output gain 0.1', he_init(DIMS, seed=s, output_gain=0.1)),
                         ('PyTorch default', torch_to_numpy(TorchFFN(DIMS)))]:
        schemes.setdefault(name, []).append(init_stats(params, X_train, y_train))

print(f'{"initialisation":<22}{"initial loss":>16}{"mean max p":>14}{"logit std":>12}{"active L1":>11}{"active L2":>11}')
init_summary = {}
for name, runs in schemes.items():
    m = {k: (np.mean([r[k] for r in runs]), np.std([r[k] for r in runs])) for k in runs[0]}
    init_summary[name] = {k: [float(a), float(b)] for k, (a, b) in m.items()}
    print(f'{name:<22}{m["loss"][0]:>9.3f} ± {m["loss"][1]:.3f}{m["max_prob"][0]:>14.3f}{m["logit_std"][0]:>12.3f}'
          f'{m["active_1"][0]:>11.0%}{m["active_2"][0]:>11.0%}')
print(f'Reference: ln 11 = {np.log(11):.3f}, uniform max p = {1 / 11:.3f}')

untrained_val_acc = float((np_net.predict(X_val) == y_val).mean())
print(f'Untrained NumpyFFN (He, seed {SEED}) validation accuracy: {untrained_val_acc:.1%} (chance 9.1%)')

fig, ax = plt.subplots(figsize=(6, 2.8), layout='constrained')
for i, (name, runs) in enumerate(schemes.items()):
    vals = [r['loss'] for r in runs]
    ax.scatter(np.full(len(vals), i) + np.linspace(-0.12, 0.12, len(vals)), vals, s=14,
               color=['#c0504d', '#e39b3b', '#2f5d8a'][i])
ax.axhline(np.log(11), color='grey', ls='--', lw=0.8)
ax.text(-0.3, np.log(11) + 0.04, 'ln 11 = 2.398 (uniform guess)', color='grey', fontsize=8, ha='left', va='bottom')
ax.set_xticks(range(len(schemes)), list(schemes))
ax.set(ylabel='Initial cross-entropy (train)', title='Untrained loss for three initialisations, 10 seeds each')
fig.savefig(OUT_DIR / 'fig_init_comparison.png', bbox_inches='tight')
plt.show()

# %% [markdown]
# **Reading the table.** All three keep roughly half of the ReLU units active, so no layer is dead. The
# difference is the size of the logits. He initialisation preserves the signal's variance through every
# layer, so the logits have a standard deviation near 1 and the untrained network already makes confident,
# random guesses: its loss is above $\ln 11$ and varies a lot between seeds. PyTorch's default
# (uniform with bound $1/\sqrt{n_\text{in}}$, variance $1/(3n_\text{in})$) shrinks the signal at each layer, so
# the logits are close to zero and the loss starts almost exactly at $\ln 11$. Scaling only the output layer of
# the He initialisation gives the same near-uniform start while keeping He's well-scaled hidden layers.
# Either near-uniform option is a sensible starting point for training in Section 3.

# %% [markdown]
# ## 9 · Hand-over to the training chapter, and summary
#
# `ffn.py` is the shared module: the backpropagation chapter can import `NumpyFFN` (its `forward` returns the
# cache of $Z^{(l)}$ and $H^{(l)}$ that backprop needs) and `TorchFFN` (with an optional `dropout` argument
# for the regularisation experiments). The initial weights below are saved so both training runs can start
# from identical parameters.

# %%
init_for_training = he_init(DIMS, seed=SEED, output_gain=0.1)
np.savez(OUT_DIR / 'ffn_init_seed30.npz', **init_for_training)

results = {
    'environment': env,
    'architecture': {'dims': list(DIMS), 'parameters_per_layer': per_layer, 'parameters_total': sum(per_layer)},
    'worked_example': {'file': str(f_train[EX]), 'label': y_ex, 'word': WORDS[y_ex],
                       'x0_band0_mean': float(x_ex[0]), 'x80_band0_max': float(x_ex[80]),
                       'z1_0_by_hand': manual, 'active_relu_layer1': active1, 'active_relu_layer2': active2,
                       'probs_numpy': p_np.tolist(), 'probs_pytorch': p_t.tolist(),
                       'max_abs_diff_float32': diff32, 'max_abs_diff_float64': diff64},
    'all_recordings_check': {'numpy_to_torch': check_np_to_t, 'torch_to_numpy': check_t_to_np},
    'initialisation_study': init_summary,
    'untrained_validation_accuracy': untrained_val_acc,
}
(OUT_DIR / 'results.json').write_text(json.dumps(results, indent=2))

print('Summary for the chapter')
print(f'  Architecture {DIMS[0]}-{DIMS[1]}-{DIMS[2]}-{DIMS[3]}, ReLU hidden layers, softmax output, '
      f'{sum(per_layer):,} parameters (identical in NumPy and PyTorch).')
print(f'  Worked example {f_train[EX]}: max |NumPy - PyTorch| over all layers '
      f'{max(diff32.values()):.1e} (float32), {max(diff64.values()):.1e} (float64).')
print(f'  All 451 recordings: max probability difference {check_np_to_t["probs"]:.1e} '
      f'(NumPy->PyTorch) and {check_t_to_np["probs"]:.1e} (PyTorch->NumPy); same predicted word for 100%.')
print(f'  Untrained loss: He {init_summary["He"]["loss"][0]:.2f}, He + output gain 0.1 '
      f'{init_summary["He, output gain 0.1"]["loss"][0]:.2f}, PyTorch default '
      f'{init_summary["PyTorch default"]["loss"][0]:.2f} (ln 11 = 2.40).')
print(f'  Saved: {sorted(p.name for p in OUT_DIR.iterdir())}')
