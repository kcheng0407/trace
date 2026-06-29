# TRACE

Code for "TRACE: Time-series Retention and Graph-Guided Attention for Clinical Explanations" (ICLR 2027).

## Setup

```bash
pip install -r requirements.txt
```

## Data

TRACE evaluates on three clinical time-series benchmarks. Raw data must be obtained separately:

| Dataset | Source | Variables |
|---------|--------|-----------|
| P12 | [PhysioNet Challenge 2012](https://physionet.org/content/challenge-2012/) | 36 |
| P19 | [PhysioNet Challenge 2019](https://physionet.org/content/challenge-2019/) | 34 |
| MIMIC-III | [PhysioNet (credentialed)](https://physionet.org/content/mimiciii/) | 103 |

Place raw data under `data/rawdata/{P12,P19,MIMICIII}/` following the layout below:

```
data/rawdata/P12/set-a/*.txt, set-b/*.txt, set-c/*.txt
data/rawdata/P19/training_setA/*.psv, training_setB/*.psv
data/rawdata/MIMICIII/CHARTEVENTS.csv, LABEVENTS.csv, ...
```

Preprocessing runs automatically on first load, or manually:

```bash
cd data && python data_init.py
```

Processed `.npy` files are cached to `data/processed_data/<DATASET>/`. Copy or symlink them to `data/<DATASET>/` for subsequent runs.

## Training

Train TRACE on P12 (single seed):

```bash
bash ours/scripts/train.sh 100
```

To reproduce the full 5-seed protocol:

```bash
for seed in 100 101 102 103 104; do
  bash ours/scripts/train.sh "$seed"
done
```

For P19, override environment variables:

```bash
TRACE_HEADS=8 TRACE_LAYERS=3 DATA=P19 bash ours/scripts/train.sh 100
```

### Architecture configuration

| Env Variable | Description | P12 | P19 |
|---|---|---|---|
| `TRACE_HEADS` | Number of retention heads | 4 | 8 |
| `TRACE_LAYERS` | Number of stacked retention layers | 1 | 3 |
| `TRACE_NO_SOFTMAX` | Use linear retention (no softmax) | true | true |
| `TRACE_FFN` | Add FFN block after each retention | true | true |

## Attribution

Compute exact decomposition attribution on a trained checkpoint:

```python
from ours.model import Model
from ours.attribution import exact_decomposition

# Load model and data ...
C, bias, y_hat = exact_decomposition(model, arr, mask, time)
# Invariant: y_hat == C.sum(dim=(1,2)) + bias  (to machine precision)
```

## Project Structure

```
trace_code/
├── data/
│   ├── data_init.py           # Batch preprocess all datasets
│   ├── data_utils.py          # Per-dataset preprocessing functions
│   └── preprocess_mimic_iii.py
├── ours/
│   ├── model.py               # TRACE model architecture
│   ├── train.py               # Training loop (alternating optimisation)
│   ├── attribution.py         # Exact decomposition & Integrated Gradients
│   ├── utils.py               # Data loading, splits, normalisation
│   └── scripts/
│       └── train.sh           # Shell script for single-seed training
├── requirements.txt
└── README.md
```

## License

MIT
