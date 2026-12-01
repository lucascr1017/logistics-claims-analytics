# Logistics Claims Analytics
[简体中文](README.md) | [English](README.en.md)

Risk classification and payout prediction for express-logistics claims: given a claim
case (claimed amount, insured value, route, node statistics, delivery delays), predict
**(a) the actual payout** and **(b) the claim-risk tier** (reasonable / over-claim /
severe over-claim), and enforce the business risk-ratio requirement in the final output.

> **Origin**: competition project for *The 6th MathorCup Mathematical Application Challenge — Big Data Competition (2025), Track B: Logistics Claims Risk Identification and Service Upgrade*
> (logistics-claims track). Core modelling and programming were completed independently
> by the author. The competition data is **not** redistributed.

## Business background

Claims handlers need to estimate the payout of a case early (to reserve budget and speed
up settlement) and to flag claims whose payout gap suggests over-claiming. Both tasks share
one feature pipeline but differ in label definition and evaluation, and the business
requires that in any batch at least 85% of cases are labelled *reasonable* while *severe*
cases stay below 3%.

## Tech stack

- Python 3.10+ (validated on 3.12)
- pandas / NumPy, scikit-learn
- XGBoost, LightGBM, CatBoost (stacking base learners)
- imbalanced-learn (SMOTEENN), SciPy
- pytest

## Model architecture

```
raw claim tables ──► fold-safe feature builder ──► model ──► post-processing ──► output
                     │
                     ├─ 47-column explicit safe whitelist (target-derived columns excluded)
                     ├─ smoothed target encoding for 8 categorical keys (OOF inside the fold)
                     └─ route aggregates (24) recomputed inside the training fold only
```

**Regression (payout)** — `stacking_regression.py`
- outer 5-fold **GroupKFold by city_pair**; inner 3-fold OOF for XGB/LGB/CatBoost;
- Ridge meta-model trained on inner OOF only; early stopping always on a hold-out carved
  from the *training* fold;
- predictions clipped to `[0, claimed amount]`;
- optional claim-quartile tiered models (same tier definition fitted on the training fold).

**Classification (risk tier)** — `classification.py`
- claim-quartile tiers; per-tier XGBoost with **in-fold SMOTEENN** (capped sampling);
- small/single-class tiers fall back explicitly (global model or constant probabilities,
  never a silent zero);
- business post-processing: reasonable ≥ 85%, severe ≤ 3%, applied to fold-out predictions;
- entropy-based confidence bins reported on out-of-fold probabilities.

**Data contract** — `data_io.py` verifies label alignment (Δ(payout − claim) row-by-row),
the safe whitelist and the absence of target-derived columns before any model is trained.

## Repository layout

```
logistics-claims-analytics/
├── src/claims_pipeline/
│   ├── config.py                 # portable data roots + feature whitelist/constants
│   ├── data_io.py                # dual-header readers, alignment & whitelist guards
│   ├── features.py               # fold-safe target encoding + route aggregates
│   ├── stacking_regression.py    # honest stacking, early stopping, business clip
│   ├── classification.py         # tiered XGB + in-fold SMOTEENN + ratio post-processing
│   └── official_experiment.py    # full ablation entry (requires private data root)
├── scripts/
│   ├── run_sample.py             # end-to-end demo on the synthetic sample
│   └── generate_sample_data.py   # regenerates the synthetic sample (fixed seed)
├── tests/                        # 31 pytest checks (run on the sample)
├── data/
│   ├── DATA_DICTIONARY.md        # schema, field roles, alignment rule
│   ├── schema/                   # header-only schema files for the two tables
│   └── sample/                   # SYNTHETIC sample data (not competition data)
├── docs/
│   ├── OFFICIAL_EXPERIMENT.md    # official ablation report (private-data metrics)
│   └── RESULTS_SUMMARY.md        # condensed metric sheet
├── outputs/sample/               # committed sample run result (JSON)
├── README.md  README.en.md
├── requirements.txt  .gitignore
```

## How to run

```bash
python -m venv .venv && .venv/Scripts/activate     # Windows
pip install -r requirements.txt
pip install -e .            # editable install so `claims_pipeline` is importable
# offline: pip install -e . --no-deps --no-build-isolation

# 1) tests (synthetic sample, no private data)
python -m pytest tests -q -p no:cacheprovider

# 2) end-to-end sample run (~10 s, writes outputs/sample/sample_results.json)
python scripts/run_sample.py

# 3) official experiment (requires the private competition tables)
#    expected layout: $CLAIMS_DATA_ROOT/{feature_engineered/{train,test}.csv, labels/q1_labels.xlsx}
set CLAIMS_DATA_ROOT=D:\path\to\private\data        # Windows
python -m claims_pipeline.official_experiment --stage all
```

`config.py` resolves every path from `CLAIMS_DATA_ROOT` or from the bundled sample; no
absolute path is hard-coded.

## Results

### A. Official competition data (private, 11167 train / 2792 inference rows)

| Task | Model | Metric |
|---|---|---|
| Payout regression | XGBoost | R² 0.7512, MAE 97.74 |
| Payout regression | LightGBM | R² 0.7485, MAE 97.91 |
| Payout regression | CatBoost | R² 0.7582, MAE 97.12 |
| Payout regression | **Stacking (plain)** | **R² 0.7585, MAE 96.77, RMSE 138.46** |
| Payout regression | Stacking (tiered) | R² 0.7551, MAE 97.39 |
| Risk classification | Global XGB | Acc 0.9747, Macro-F1 0.8027, severe F1 0.5761 |
| Risk classification | Tiered XGB | Acc 0.9750, Macro-F1 0.8096, severe F1 0.5957 |
| Risk classification | **Tiered + SMOTEENN** | **Acc 0.9739, Macro-F1 0.8132, severe F1 0.6162** |

Inference on the 2792-row evaluation set: no NaN, no out-of-bound predictions, risk ratios
89.68% / 7.34% / 2.97% (business constraint satisfied). Full ablation and historical
comparison: `docs/OFFICIAL_EXPERIMENT.md`.

### B. Synthetic sample (shipped, **not comparable**)

`python scripts/run_sample.py` (2 folds, 20 trees, 1200 synthetic rows) prints the demo
metrics and writes `outputs/sample/sample_results.json`. The sample is easier than the real
data by construction; its numbers only prove the pipeline runs end-to-end.

## Assumptions & limitations

- **Competition data is private**: official metrics cannot be reproduced without
  `CLAIMS_DATA_ROOT`; only aggregate metrics and the trained-pipeline design are shared.
- The synthetic sample preserves the schema and a simplified payout<claim structure, not the
  real distributions — sample metrics must never be quoted as project results.
- The business ratio constraint is applied to out-of-fold predictions; on the official OOF it
  was non-binding (raw severe share < 3%), it only binds on some inference batches.
- Tiering is defined by claim quartiles (consistent across train/validation/inference); using
  payout quantiles instead would leak target information into the routing rule.
- The label file must stay row-aligned with the training table; the pipeline fails loudly if
  the Δ assertion is not 100%.

## Personal contribution

- Independently designed and implemented the modelling pipeline for the competition entry:
  feature engineering, stacking/tiered models, classification with re-sampling and business
  post-processing, and the ablation experiments.
- Later refactored the project for correctness and reproducibility (fold-safe encodings,
  leakage whitelist, honest stacking, alignment guards, 31 automated tests); the refactor and
  verification were AI-assisted.

## License

The competition statement and private data belong to their respective owners. Code in this
repository is shared for portfolio purposes only.
