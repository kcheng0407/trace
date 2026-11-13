# Implementation and reproduction notes

Release of the revised manuscript (2026-11-13). Every model in the paper was
trained with the model, data loader and training loop of this repository.

## Changes since the first release

### 1. Signal-attention grouping

Signal attention aggregates the `K` variables of one time step into a single
token. The first release flattened the latent states in variable-major order,
so a group of `K` tokens could mix time steps of one variable and cross
variable boundaries. The layer now exchanges the variable and time axes before
grouping:

```python
# first release
x = x.permute(0, 1, 3, 2)      # [B, K, T', D]
B, N, L, D = x.size()
x = x.reshape(B * L, N, D)     # groups do not correspond to time steps

# this release
x = x.permute(0, 3, 1, 2)      # [B, T', K, D]
B, L, N, D = x.size()
x = x.reshape(B * L, N, D)     # one group per (patient, time step)
```

The output is `[B, T', D]` with one token per time step, in time order, and
this is the sequence that enters the retention stack. In `ours/attribution.py`
the cached forward, the backward step `_backprop_signal_attn` and the
positional term of the bias use the same layout, so no permutation has to be
inverted any more.

The first release inherited these lines from the released GARLIC
implementation (`SignalAttentionLayer.forward`), whose paper defines the
attention over the signals of one time step. The GARLIC rows of the revised
paper are trained with the same two-line change.

`tests/test_attribution.py::test_signal_attention_groups_the_variables_of_one_time_step`
checks the property directly: changing all variables at one time step changes
the output token of that time step and no other.

### 2. Retention decay

```text
R[t, j] = (Q[t] @ K[j]) / sqrt(head_dim) * D[t, j]
D[t, j] = gamma_h ** (t - j)  for j <= t,   0 otherwise
gamma_h = sigmoid(gamma_logit[h])            one learned parameter per head
```

`D` does not depend on the input. The first release used a uniform causal
weighting (`gamma = 1`); the decay is now learned. Fixing `gamma = 1` is the
"no decay" arm of the ablation table in the paper.

### 3. Measurement-level credit

The decay imputation is linear in the measurements for a fixed observation
pattern:

```text
x_tilde[t] = x[t]                                          if observed
x_tilde[t] = d[t] * x[last(t)] + (1 - d[t]) * mean_s x[s]  if missing
```

`exact_decomposition(..., target='observed')`, the default, passes the backward
sweep through this map, so the credit of an imputed entry goes to the
measurements it was computed from and `C` is zero where nothing was measured.
`target='imputed'` stops at the imputed input. Both variants have the same
total and the same bias.

### 4. Configurations and tuning

`ours/scripts/train.sh` holds the configurations of Table 5. On P12 and P19 the
window, feature and hidden sizes, the batch size, the reconstruction optimiser
settings, the graph weight and the training schedule are GARLIC's published
values and are not tuned. Three settings are tuned on an 18-point grid:

```text
P12   lr_cls {1e-5, 3e-5, 1e-4}  x  wd_cls {1e-5, 1e-4, 1e-3}  x  layers {1, 2}
P19   lr_cls {1e-4, 3e-4, 1e-3}  x  wd_cls {1e-5, 1e-4, 1e-3}  x  layers {1, 3}
```

The grid point with the highest validation AUPRC on seed 100 is trained with
seeds 100 to 104. Within a run the retained checkpoint is the one with the
lowest validation classification loss. `LR_CLS`, `WD_CLS` and `LAYERS` override
the preset of the launcher.

## Attribution operators

- **Activations.** ReLU and GELU use the rescale multiplier `f(z) / z`, which
  reproduces the activation exactly at the evaluated point.
- **LayerNorm.** Exact Jacobian `J[output, input]`, scaled by the learned gain
  of the output coordinate. A unit test compares it with autograd.
- **GroupNorm.** The model applies GroupNorm to `[batch, hidden, time]`, so the
  statistics of a head pool over its channels and over time. The release uses
  the matching cross-time vector-Jacobian and Jacobian-vector products, both
  checked against autograd.
- **Attention and retention.** Weights are held at their evaluated values and
  the credit follows the value path.
- **Bias.** The default API accumulates every additive constant on its own
  (layer biases, positional encodings, mask terms, normalization intercepts).
  A wrong backward operator therefore shows up as a completeness gap; the test
  suite corrupts the graph backward on purpose and checks that the gap appears.

## Data and preprocessing

- **Split.** One stratified 80/10/10 split with a fixed random state, shared by
  all seeds.
- **Normalisation.** Each variable is z-scored with the statistics of its
  observed entries. By default the statistics are computed over the whole
  cohort, the convention of the released GARLIC loader. `TRACE_ZSCORE=train`
  computes them on the training split only and applies them to every patient.
- **P19 label.** The target is the maximum `SepsisLabel` over a patient's rows,
  and the input is restricted to the first 48 hours.
- **MIMIC-III records.** One record per hospital admission of an adult ICU
  patient, built from its first 48 hours, following the Warpformer
  preprocessing used by GARLIC.
- **Time units.** P12 timestamps are stored in minutes, P19 and MIMIC-III
  timestamps in hours, and `prepare_batch` divides all of them by 60. The
  scaling cancels in the max-normalized gaps of the decay imputation.
- **Imputation gaps** are divided by their maximum over the batch.
- **Reconstruction loss** is the mean squared error on the observed entries
  divided by the mask mean.
- **Whole-record model.** GroupNorm pools over the complete sequence and the
  temporal attention reads the whole record.

## Validation

`RELEASE_VALIDATION.json` records the checks run on this release.

- 13 unit tests pass.
- The synthetic completeness check passes in single and double precision.
- The trained checkpoints of Table 1 load with `strict=True`. Scoring the whole
  test split with this release reproduces the reported metrics on P12, P19 and
  MIMIC-III for all five seeds, and the logits are identical to those of the
  experiment code.
- A two-epoch run of the P12 preset reproduces the first two epochs of the
  paper's training log.

## Not included

This repository contains the model, the exact attribution, the training loop,
the preprocessing and the manuscript figures. It does not contain trained
checkpoints, patient data, the baseline implementations, or the drivers of the
gROAR and perturbation experiments. The dependencies in `requirements.txt` are
lower bounds, not a locked environment.
