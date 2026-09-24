# Implementation and reproduction notes

Release synchronization: 2026-09-24.

## Source of the manuscript results

The experiment drivers for attribution caches, reconstruction error, and speed
import `trace_experiments/ours` and load its trained checkpoints. The local `trace/ours/model.py`
and `trace/ours/attribution.py` are byte-identical to those two files in
`trace_experiments/ours`, and this release carries the same normalization
operators and the same independent bias sweep. It keeps the prediction path and
checkpoint parameter names. Experimental auxiliary heads and unfinished ablation
machinery are not part of the release.

The paper title is **TRACE: Temporal Relevance Attribution for Clinical
Explanations**. ICLR 2027 identifies the current manuscript format/review
context, not an acceptance or publication claim.

## Attribution operators

- **LayerNorm:** `J[output, input]` scales by the output coordinate's learned
  gamma. A unit test compares the complete Jacobian with PyTorch autograd.
- **GroupNorm:** the model applies GN to `[batch, hidden, time]`; each head's
  statistics pool over both time and its channels. The release uses the
  matching cross-time VJP and JVP and checks both against autograd, including
  influence on other time positions.
- **Bias:** the default API accumulates affine constants independently, using
  the paper verification sweep. Residual bias is available explicitly for
  compatibility. Both modes produce the same contributions.
- **Imports and precision:** package-style imports work; temporary tensors
  follow the actual input dtype, including `model.double()` without changing
  PyTorch's global default dtype.
- **Defaults and launchers:** softmax-free retention and GELU FFNs default to
  enabled, and each dataset has its full recorded training preset. The shell
  wrapper supports `DRY_RUN=1` for review without training.
- **Preprocessing paths:** generated files are rooted in `data/processed_data`,
  can be loaded there without manual copying, and preprocessing accepts a
  selected dataset list.

## Implementation notes

### 1. Retention weighting

The retention coefficient is

```text
R[t,j] = (Q[t] @ K[j]) / sqrt(head_dim) * D[t,j],  D[t,j] = 0 for j > t.
```

`D` is input-independent. The released configuration uses the uniform causal
weighting `D[t,j] = 1` for `j <= t` (`gamma = 1`); the `gamma_logit` parameter
is kept for checkpoint compatibility and does not affect outputs in this
configuration. RetNet's exponential form `gamma**(t-j)` is a supported
generalization of the same derivation; using it requires retraining and
regenerating caches. The input-decay imputation front end is a separate module.

### 2. Signal-attention grouping

`SignalAttentionLayer.forward` flattens the `[K, T']` latent states in
variable-major order and applies attention to consecutive groups of `K` tokens;
the group index is the position index of the temporal core. This follows the
GARLIC front end. The reshape is a fixed permutation of the same tokens, and the
attribution inverts exactly that permutation, so the decomposition is exact.

### 3. Normalization

The loader z-scores each variable with per-variable statistics of its observed
entries computed over the cohort, following the released GARLIC preprocessing.
The statistics are label-free, and every compared method consumes the same
preprocessed tensors.

### 4. Reproduction details

- The P19 target is the maximum `SepsisLabel` over each source patient's rows;
  the input is restricted to the first 48 hours (patient-level label).
- P12 timestamps are stored in minutes; P19 and MIMIC-III timestamps are stored
  in hours. The shared `prepare_batch` divides all datasets by 60. Uniform
  scaling cancels in the max-normalized input-decay gaps; check the conversion
  before labeling exported time axes.
- Input-decay gaps are divided by a batch-wide maximum, so reproducing cached
  outputs requires the same batch composition.
- The reconstruction loss is the observed-entry MSE divided by the mask mean.
- GroupNorm pools over the complete sequence and the temporal attention reads
  the whole record: the released model is a whole-record predictor.

## Validation

The test suite checks normalization against autograd, float32/float64
independent completeness against an ordinary forward, residual-mode agreement,
and deliberate corruption of the graph backward. It also checks the supported
softmax/no-FFN ablation, rejects unsupported variants, and verifies dataset
launch and cache paths using synthetic fixtures.

The release additionally compares existing P12 and P19 seed-100 checkpoints on
two cached inputs each with the paper implementation; forward outputs and
contributions agree exactly. Numerical results are recorded in
`RELEASE_VALIDATION.json`.

## Assets not included

This repository contains training and attribution code plus the six manuscript
figure PDFs. It does not package the experiment workspace's gROAR
ranking/retraining runner, full benchmark launchers, trained checkpoints,
exact dataset/split manifests, hyperparameter-search logs, or figure-generation
sources. The runtime dependencies are lower bounds, not a locked environment.
