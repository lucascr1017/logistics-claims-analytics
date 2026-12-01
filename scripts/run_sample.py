# -*- coding: utf-8 -*-
"""Run the pipeline on the bundled **synthetic** sample (small, CPU friendly).

This is a demo / smoke run, NOT the official competition experiment.
Official results are documented in ``docs/OFFICIAL_EXPERIMENT.md``.

    python scripts/run_sample.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from claims_pipeline import classification, data_io, stacking_regression  # noqa: E402
from claims_pipeline import config as C  # noqa: E402


def main() -> None:
    C.use_sample()
    out_dir = C.OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    tr, te = data_io.load_fe()
    q1 = data_io.load_q1()
    align = data_io.verify_alignment(tr, q1)
    print(f"[sample] train={tr.shape} test={te.shape} labels={align['label_counts']}")

    reg_cfg = stacking_regression.RegConfig(
        outer_folds=2, inner_folds=2, n_estimators=20, es_rounds=5,
        min_tier=40, te_folds=3, n_jobs=2,
    )
    reg = stacking_regression.run(tr, reg_cfg, log=lambda *_: None)

    cls_cfg = classification.ClsConfig(
        outer_folds=2, n_estimators=20, min_tier=40, te_folds=3, n_jobs=2,
    )
    cls = classification.run(tr, data_io.labels_from_q1(q1), cls_cfg, log=lambda *_: None)

    payload = {
        "mode": "synthetic-sample",
        "note": "Demo run on synthetic data; not the official competition experiment.",
        "alignment": align,
        "regression": {
            "n_features": reg["n_features"],
            "metrics_oof_clipped": reg["metrics_oof_clipped"],
            "guards": reg["guards"],
        },
        "classification": {
            "metrics_before": cls["metrics_before"],
            "metrics_after": cls["metrics_after"],
            "rates_after": cls["rates_after"],
            "guards": cls["guards"],
        },
    }
    path = out_dir / "sample_results.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[sample] regression  R2={reg['metrics_oof_clipped']['R2']:.4f} "
          f"MAE={reg['metrics_oof_clipped']['MAE']:.2f}  features={reg['n_features']}")
    print(f"[sample] classification Acc={cls['metrics_after']['accuracy']:.4f} "
          f"MacroF1={cls['metrics_after']['macro_f1']:.4f}")
    print(f"[sample] results -> {path}")


if __name__ == "__main__":
    main()
