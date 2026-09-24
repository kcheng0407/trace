# TRACE: Temporal Relevance Attribution for Clinical Explanations

Companion implementation for the TRACE manuscript, currently prepared in the
ICLR 2027 review format. This is not a claim of conference acceptance.

TRACE predicts patient-level outcomes from irregular clinical time series and
attributes the prediction **logit** to imputed variable–time inputs. The pipeline
combines decay imputation, per-variable encoders, time-lag attention, learned
graph propagation, signal attention, a softmax-free retention core, and temporal
attention with a classifier.

[Architecture](trace_fig/trace_architecture.pdf) ·
[Case studies](trace_fig/case_studies.pdf) ·
[Implementation and reproduction notes](REPRODUCIBILITY.md)

**Implementation status.** The release contains the LayerNorm and cross-time
GroupNorm attribution operators and the independent bias accumulation used by
the paper's experiment code. On the released checkpoints its forward outputs and
contributions match the paper implementation exactly (`RELEASE_VALIDATION.json`).
The retention core uses an input-independent causal weighting; the released
configuration is the uniform causal weighting (`gamma = 1`). See
[implementation notes](REPRODUCIBILITY.md#implementation-notes).

## Setup and numerical checks

Run commands from the repository root unless stated otherwise.

```bash
pip install -r requirements.txt
python3 -m ours.verify_completeness
python3 -m ours.verify_completeness --dtype float32
python3 -m unittest discover -s tests -v
```

The verifier uses synthetic inputs on CPU and compares an independently
accumulated decomposition with a separate model forward pass. No clinical data
or trained checkpoint is needed. These checks do not reproduce the paper's
accuracy, speed, or gROAR benchmarks.

## Data

Obtain datasets separately and follow their access requirements. No raw records,
patient caches, or model checkpoints are included in this repository.

| Dataset | Source | Variables | Target in this implementation |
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

Preprocess only the dataset(s) you have:

```bash
python3 -m data.data_init P12
python3 -m data.data_init P19 MIMICIII
```

Preprocessed files are written to `data/processed_data/<DATASET>/` regardless
of the shell's working directory. Training loads these files automatically;
existing `data/<DATASET>/` caches remain supported and take precedence.
If neither cache exists, the loader preprocesses that dataset from raw data.

## Training

The launcher selects a full per-dataset preset, including the window, losses,
learning rates, and weight decays. `DATA=P19` no longer keeps P12's optimizer
settings. Inspect a command without starting training:

```bash
DRY_RUN=1 DATA=P19 bash ours/scripts/train.sh 100
```

Train one seed, or all five seeds on the same fixed train/validation/test split:

```bash
bash ours/scripts/train.sh 100
DATA=P19 bash ours/scripts/train.sh 100
DATA=MIMICIII bash ours/scripts/train.sh 100

for seed in 100 101 102 103 104; do
  bash ours/scripts/train.sh "$seed"
done
```

`DEVICE=cpu` or `DEVICE=cuda:0` selects the device. The wrapper runs from the
repository root, saving logs under `logs/<DATASET>/` and checkpoints under
`models/<DATASET>/<DATASET>_seed<SEED>_<run-id>_best_model.pth`.
These are five training seeds, **not five cross-validation folds**.

| Setting | P12 | P19 | MIMIC-III |
|---|---:|---:|---:|
| `TRACE_HEADS` | 4 | 8 | 8 |
| `TRACE_LAYERS` | 1 | 3 | 1 |
| Window size | 7 | 9 | 7 |
| Feature / hidden dimension | 32 / 128 | 32 / 128 | 32 / 128 |
| Classification learning rate | 1.41e-5 | 3.16e-4 | 2.00e-4 |
| Reconstruction learning rate | 2.15e-4 | 4.96e-4 | 3.00e-4 |

`TRACE_NO_SOFTMAX=true` and `TRACE_FFN=true` are the model defaults and the
launcher defaults. Override architecture environment variables explicitly when
loading a checkpoint with a different configuration. Presets are drawn from
the experiment launchers.

## Attribution

The public API works both as a package and from the `ours/` directory:

```python
from ours.model import Model
from ours.attribution import exact_decomposition

# model: configured and loaded checkpoint, in eval mode
# arr, mask: [batch, time, variable]; time: [time, batch]
C, bias, logit = exact_decomposition(model, arr, mask, time)
reconstructed_logit = C.sum(dim=(1, 2)) + bias
probability = logit.sigmoid()
```

`C` already equals `g * x_tilde`: **do not multiply it by the input again**.
It covers both observed and imputed entries. Positive contributions increase
the logit; negative contributions decrease it. Attribution follows the frozen
value path; it does not explain how the attention weights were generated.

The default `bias_mode="independent"` accumulates layer biases, positional
encodings, mask terms, and normalization intercepts. Compare the reconstructed
logit to a separate `model(arr, mask, time)[0]` to check completeness. To retain
the old residual-bias convention, use `bias_mode="residual"`; this returns the
same `C`, but its bias is `logit - C.sum(...)`, so its completeness identity is
true by construction and does not test correctness on its own.

Supported decomposition variants are causal ungated retention with GroupNorm,
the softmax ablation, and optional GELU FFNs. RMSNorm, gated retention, and
SwiGLU attribution raise explicit errors rather than silently returning an
unsupported result.

## Paper figures

`trace_fig/` contains only the six vector PDFs directly referenced by the
current manuscript, including appendix figures:

- [Architecture](trace_fig/trace_architecture.pdf)
- [Combined case studies A–D](trace_fig/case_studies.pdf)
- [P12 observation survival](trace_fig/P12_starvation.pdf)
- [P19 observation survival](trace_fig/P19_starvation.pdf)
- [P12 attribution correlation](trace_fig/P12_correlation.pdf)
- [P19 attribution correlation](trace_fig/P19_correlation.pdf)

The case-study figure shows the cached observations and attributions of the
released checkpoints. Editable artwork and figure-generation scripts remain in the manuscript
workspace. Raw case arrays, previews, unused variants, and LaTeX build files
are not part of this release.

## Repository layout

```text
ours/model.py                 Prediction architecture
ours/attribution.py           Exact value-path decomposition and IG
ours/verify_completeness.py    Data-free diagnostic and reusable check function
ours/train.py                 Alternating training loop
ours/scripts/train.sh         Dataset-specific single-seed launcher
data/                         Preprocessing and data loading helpers
tests/                        Numerical and documented-entry-point regressions
trace_fig/                    Six manuscript figure PDFs
REPRODUCIBILITY.md             Provenance, implementation notes, and release scope
```

## License

MIT. Dataset terms apply separately to the underlying clinical data.
