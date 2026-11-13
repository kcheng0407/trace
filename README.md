# TRACE: Temporal Relevance Attribution for Clinical Explanations

Code for the TRACE manuscript (revised version, under review).

TRACE predicts a patient-level outcome from an irregular clinical time series
and decomposes the prediction **logit** exactly into one signed contribution
per measurement, in a single backward pass. The pipeline is decay imputation,
per-variable encoders, time-lag attention, a learned graph, signal attention
over the variables of each time step, a softmax-free retention core, temporal
attention and a classifier.

[Architecture](trace_fig/trace_architecture.pdf) ·
[Case studies](trace_fig/case_studies.pdf) ·
[Implementation and reproduction notes](REPRODUCIBILITY.md)

## What changed in this revision

1. **Signal attention groups the variables of one time step.** The earlier
   release reshaped a variable-major tensor `[B, K, T', D]` directly into
   `[B*T', K, D]`, so a group did not hold the `K` variables of one time step.
   The layer now exchanges the two axes first
   (`SignalAttentionLayer.forward` in `ours/model.py`), and the sequence that
   enters retention is one token per time step, in time order. The backward
   sweep and the bias accumulation in `ours/attribution.py` follow the same
   layout. A unit test checks that changing one time step changes only the
   output token of that time step.
2. **Learned retention decay.** `D[t, j] = gamma_h ** (t - j)` with one learned
   `gamma_h = sigmoid(gamma_logit[h])` per head. The earlier configuration used
   a uniform causal weighting (`gamma = 1`).
3. **Measurement-level credit.** The imputation is linear in the measurements
   for a fixed observation pattern, so the backward sweep passes through it.
   `exact_decomposition` now credits only real measurements by default
   (`target='observed'`). The total and the bias are unchanged.
4. **Training configuration.** The launcher holds the configurations of
   Table 5 of the paper. On P12 and P19 only the classifier learning rate, its
   weight decay and the number of retention layers are tuned (18-point grid).
5. **Train-only normalisation** is available with `TRACE_ZSCORE=train`.

All models in the paper were retrained with this code.
`RELEASE_VALIDATION.json` records that this release reproduces the test
metrics of Table 1 from the trained checkpoints of all three datasets.

## Setup and numerical checks

Run commands from the repository root.

```bash
pip install -r requirements.txt
python3 -m ours.verify_completeness
python3 -m ours.verify_completeness --dtype float32
python3 -m unittest discover -s tests -v
```

The verifier builds a small model on synthetic inputs (CPU, no data and no
checkpoint needed) and compares the decomposition, with its independently
accumulated bias, against an ordinary forward pass. The tests check the
normalization operators against autograd, completeness in single and double
precision, the time-step grouping, the decay, measurement-level credit, and
that a deliberately corrupted backward operator is detected.

## Data

Obtain the datasets separately and follow their access requirements. No raw
records, patient caches or model checkpoints are included.

| Dataset | Source | Variables | Target |
|---|---|---:|---|
| P12 | [PhysioNet Challenge 2012](https://physionet.org/content/challenge-2012/) | 36 | In-hospital mortality |
| P19 | [PhysioNet Challenge 2019](https://physionet.org/content/challenge-2019/) | 34 | Patient-level sepsis label |
| MIMIC-III | [PhysioNet, credentialed access](https://physionet.org/content/mimiciii/) | 103 | In-hospital mortality |

Expected layout:

```text
data/rawdata/P12/
  set-a/*.txt, set-b/*.txt, set-c/*.txt
  Outcomes-a.txt, Outcomes-b.txt, Outcomes-c.txt
data/rawdata/P19/
  training_setA/*.psv, training_setB/*.psv
data/rawdata/MIMICIII/
  CHARTEVENTS.csv, LABEVENTS.csv, ICUSTAYS.csv, ADMISSIONS.csv, PATIENTS.csv, ...
```

Preprocess the dataset(s) you have:

```bash
python3 -m data.data_init P12
python3 -m data.data_init P19 MIMICIII
```

Preprocessed files are written to `data/processed_data/<DATASET>/` and loaded
from there automatically.

## Training

Train one seed, or the five seeds of the paper, on the fixed
train/validation/test split:

```bash
bash ours/scripts/train.sh 100                 # P12
DATA=P19 bash ours/scripts/train.sh 100
DATA=MIMICIII bash ours/scripts/train.sh 100

for seed in 100 101 102 103 104; do
  DATA=P12 bash ours/scripts/train.sh "$seed"
done
```

`DRY_RUN=1` prints the command without training. `DEVICE=cpu` or
`DEVICE=cuda:0` selects the device. Logs go to `logs/<DATASET>/` and
checkpoints to `models/<DATASET>/`, named after the dataset, the three tuned
settings and the seed. The five runs are five training seeds on
one split, not five cross-validation folds.

| Setting | P12 | P19 | MIMIC-III |
|---|---:|---:|---:|
| Heads / retention layers | 8 / 2 | 8 / 1 | 8 / 1 |
| Window / feature / hidden size | 3 / 16 / 128 | 9 / 32 / 512 | 7 / 32 / 128 |
| Batch size | 64 | 256 | 64 |
| Classifier learning rate / weight decay | 1e-4 / 1e-4 | 1e-3 / 1e-3 | 2e-4 / 1e-4 |
| Reconstruction learning rate / weight decay | 1e-3 / 5e-4 | 1e-3 / 1e-4 | 3e-4 / 1e-4 |
| `lambda_cls` / `lambda_graph` | 5 / 0.01 | 5 / 0.01 | 20 / 0.01 |
| Epoch cap / warm-up / early stop / stage patience | 100 / 40 / 10 / 3 | 100 / 40 / 10 / 3 | 100 / 40 / 10 / 5 |

On P12 and P19 the window, feature and hidden sizes, the batch size, the
reconstruction optimiser settings and the graph weight are GARLIC's published
values. The classifier learning rate, its weight decay and the number of
retention layers were selected on an 18-point grid by validation AUPRC
(`LR_CLS`, `WD_CLS` and `LAYERS` override the preset; the grid is listed in
`ours/scripts/train.sh`).

Test results of this code with these presets (mean ± std over seeds 100–104):

| | AUROC | AUPRC |
|---|---:|---:|
| P12 | 86.83 ± 0.90 | 58.87 ± 1.97 |
| P19 | 91.54 ± 0.47 | 58.93 ± 2.64 |
| MIMIC-III | 91.02 ± 0.22 | 68.08 ± 0.55 |

## Attribution

```python
from ours.model import Model
from ours.attribution import exact_decomposition

# model: Model(..., device=...) built on the device it runs on, with TRACE_HEADS
#        and TRACE_LAYERS set as in training, checkpoint loaded, in eval mode
# arr, mask: [batch, time, variable], unobserved entries of arr set to 0
# time: [time, batch]
C, bias, logit = exact_decomposition(model, arr, mask, time)
reconstructed_logit = C.sum(dim=(1, 2)) + bias
probability = logit.sigmoid()
```

`C[b, t, k]` is the signed contribution of the measurement of variable `k` at
time `t` to the logit. It already includes the input value: **do not multiply
it by the input again**. Positive contributions raise the logit and negative
ones lower it. `C` is zero wherever nothing was measured (the loader stores
unobserved entries as zero).
`target='imputed'` keeps the credit on the imputed input instead; the total is
the same.

Attention and retention weights are held at the values they take on the given
input, so the decomposition follows the value path. The default
`bias_mode='independent'` accumulates layer biases, positional encodings, mask
terms and normalization intercepts on their own, so comparing
`reconstructed_logit` with a separate `model(arr, mask, time)[0]` is a real
test of the backward operators. `bias_mode='residual'` returns the same `C`
with `bias = logit - C.sum(...)`, which holds by construction and tests
nothing.

Supported variants are causal ungated retention with GroupNorm (the paper
configuration), the softmax ablation, and optional GELU FFNs. RMSNorm, gated
retention and SwiGLU raise an explicit error.

## Paper figures

`trace_fig/` holds the ten vector figures of the revised manuscript.

- [Architecture](trace_fig/trace_architecture.pdf)
- [gROAR sweeps](trace_fig/groar_auprc.pdf)
- [Case studies](trace_fig/case_studies.pdf)
- [Hyperparameter sensitivity](trace_fig/sensitivity.pdf)
- [Mask-kept control](trace_fig/valueonly_control.pdf)
- [P12 observation survival](trace_fig/P12_starvation.pdf), [P19](trace_fig/P19_starvation.pdf)
- [P12 attribution correlation](trace_fig/P12_correlation.pdf), [P19](trace_fig/P19_correlation.pdf)
- [Perturbation curves without retraining](trace_fig/perturbation_curves.pdf)

## Repository layout

```text
ours/model.py                 Prediction architecture
ours/attribution.py           Exact decomposition and Integrated Gradients
ours/verify_completeness.py   Data-free completeness check
ours/train.py                 Alternating training loop
ours/scripts/train.sh         Per-dataset launcher with the paper configurations
ours/utils.py                 Data loading, split, normalisation
data/                         Preprocessing
tests/                        Numerical tests
trace_fig/                    Manuscript figures
REPRODUCIBILITY.md            Implementation notes and release scope
RELEASE_VALIDATION.json       Checks run on this release
```

## License

MIT. Dataset terms apply separately to the underlying clinical data.
