# -*- coding: utf-8 -*-
"""回归：诚实 Stacking（外层 GroupKFold + 内层 OOF + 独立早停子集）。

修复点：
1. 分层统一按“索赔金额四分位”，阈值只在训练折上拟合；
2. 目标编码 / 线路聚合全部折内拟合（见 features.FoldFeatureBuilder）；
3. Ridge 元模型只在**内层 OOF**上训练，外层验证折上评估真实样本外指标；
4. 早停 eval_set 取训练折内部子集，严禁使用外层验证折；
5. 预测数组 NaN 初始化，小样本层显式回退全局模型，断言无 NaN、无静默 0。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

from . import config as C
from .features import (
    FoldFeatureBuilder, assert_disjoint, assert_finite, carve_holdout, compute_tiers,
)


@dataclass
class RegConfig:
    outer_folds: int = 5
    inner_folds: int = 3
    n_estimators: int = 20
    es_rounds: int = 5
    holdout_frac: float = 0.12
    min_tier: int = 300
    smooth: float = 20.0
    te_folds: int = 5
    n_jobs: int = C.N_JOBS
    n_features: int = 0


def _rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true, float) - np.asarray(y_pred, float)) ** 2)))


def business_clip(pred: np.ndarray, claim: np.ndarray) -> np.ndarray:
    """业务裁剪：0 ≤ 预测 ≤ 索赔金额；索赔缺失时保持原预测。"""
    p = np.asarray(pred, dtype=float)
    c = np.asarray(claim, dtype=float)
    c = np.where(np.isfinite(c), c, p)
    return np.clip(p, C.CLIP_LOW, c)


def _metrics(y_true, y_pred) -> Dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": _rmse(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
    }


def make_models(cfg: RegConfig) -> Dict[str, object]:
    return {
        "xgb": xgb.XGBRegressor(
            n_estimators=cfg.n_estimators, max_depth=6, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=C.SEED, n_jobs=cfg.n_jobs, tree_method="hist",
            objective="reg:squarederror", eval_metric="rmse",
            early_stopping_rounds=cfg.es_rounds, verbosity=0,
        ),
        "lgb": lgb.LGBMRegressor(
            n_estimators=cfg.n_estimators, learning_rate=0.05, num_leaves=64,
            subsample=0.9, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=C.SEED, n_jobs=cfg.n_jobs, verbosity=-1,
        ),
        "cat": CatBoostRegressor(
            iterations=cfg.n_estimators, depth=6, learning_rate=0.05, l2_leaf_reg=3.0,
            random_state=C.SEED, thread_count=cfg.n_jobs, loss_function="RMSE",
            verbose=False, allow_writing_files=False, early_stopping_rounds=cfg.es_rounds,
        ),
    }


def fit_model(name: str, model, X, y, X_es, y_es, cfg: RegConfig):
    """带早停的拟合；eval_set 只来自训练折内部切分。"""
    if X_es is not None and len(X_es) >= 10:
        if name == "xgb":
            model.fit(X, y, eval_set=[(X_es, y_es)], verbose=False)
        elif name == "lgb":
            model.fit(X, y, eval_set=[(X_es, y_es)],
                      callbacks=[lgb.early_stopping(cfg.es_rounds, verbose=False),
                                 lgb.log_evaluation(0)])
        else:
            model.fit(X, y, eval_set=[(X_es, y_es)], verbose=False, use_best_model=True)
    else:
        if name in ("xgb", "cat"):
            model.set_params(early_stopping_rounds=None)
        model.fit(X, y)
    return model


def make_splits(n: int, groups: Optional[np.ndarray], k: int) -> List[np.ndarray]:
    k = int(max(2, min(k, n)))
    if groups is not None:
        n_groups = len(np.unique(groups))
        if n_groups >= 2 * k:
            return list(GroupKFold(n_splits=k).split(np.arange(n), groups=groups))
    return list(KFold(n_splits=k, shuffle=True, random_state=C.SEED).split(np.arange(n)))


def _fit_base_models(cfg: RegConfig, X_fit, y_fit, X_es, y_es) -> Dict[str, object]:
    models = make_models(cfg)
    for name, m in models.items():
        fit_model(name, m, X_fit, y_fit, X_es, y_es, cfg)
    return models


def _predict_matrix(models: Dict[str, object], X) -> np.ndarray:
    return np.column_stack([m.predict(X) for m in models.values()]).astype(float)


def fit_stack(df_fit: pd.DataFrame, y_fit: np.ndarray, groups: np.ndarray, cfg: RegConfig):
    """在给定子集上：内层 OOF → 训练 Ridge；再用全子集重拟合基模型。"""
    n = len(df_fit)
    oof = np.full((n, 3), np.nan, dtype=float)
    splits = make_splits(n, groups, cfg.inner_folds)
    for tr, va in splits:
        builder = FoldFeatureBuilder(oof_splits=cfg.te_folds, smooth=cfg.smooth)
        X_tr = builder.fit_transform(df_fit.iloc[tr], y_fit[tr])
        X_va = builder.transform(df_fit.iloc[va])
        es = carve_holdout(len(tr), cfg.holdout_frac, seed=C.SEED + 7)
        assert_disjoint(tr, tr[es], va, "inner")
        fit_rows = np.setdiff1d(np.arange(len(tr)), es)
        models = _fit_base_models(cfg, X_tr[fit_rows], y_fit[tr][fit_rows], X_tr[es], y_fit[tr][es])
        oof[va, :] = _predict_matrix(models, X_va)

    assert_finite(oof, "inner OOF")
    meta = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=1.0, random_state=C.SEED))])
    meta.fit(oof, y_fit)

    # 全子集重拟合（早停子集仍取自子集内部）
    builder = FoldFeatureBuilder(oof_splits=cfg.te_folds, smooth=cfg.smooth)
    X_all = builder.fit_transform(df_fit, y_fit)
    es = carve_holdout(n, cfg.holdout_frac, seed=C.SEED + 11)
    fit_rows = np.setdiff1d(np.arange(n), es)
    models = _fit_base_models(cfg, X_all[fit_rows], y_fit[fit_rows], X_all[es], y_fit[es])
    cfg.n_features = X_all.shape[1]
    return meta, builder, models


def run(tr: pd.DataFrame, cfg: Optional[RegConfig] = None, *, predict_test: bool = False,
        te: Optional[pd.DataFrame] = None, log=print) -> Dict[str, object]:
    cfg = cfg or RegConfig()
    y = pd.to_numeric(tr[C.TARGET], errors="coerce").values.astype(float)
    claim = pd.to_numeric(tr[C.CLAIM], errors="coerce").values.astype(float)
    groups = tr[C.CITY_PAIR].astype(str).values
    n = len(tr)

    oof_pred = np.full(n, np.nan, dtype=float)
    assigned = np.zeros(n, dtype=bool)
    per_fold: List[Dict] = []
    per_tier_pred: Dict[str, List[float]] = {t: [] for t in C.TIERS}
    per_tier_true: Dict[str, List[float]] = {t: [] for t in C.TIERS}
    skipped_tiers = 0
    fallback_rows = 0
    fold_tier_rows: Dict[int, np.ndarray] = {}

    test_sum = np.zeros(len(te), dtype=float) if (predict_test and te is not None) else None
    test_cnt = np.zeros(len(te), dtype=float) if (predict_test and te is not None) else None

    claim_te = pd.to_numeric(te[C.CLAIM], errors="coerce").values.astype(float) if (predict_test and te is not None) else None

    for f, (tr_idx, va_idx) in enumerate(make_splits(n, groups, cfg.outer_folds)):
        _, tier_tr, tier_va = compute_tiers(claim[tr_idx], claim[va_idx])
        fold_rows = {"fold": f, "n_train": len(tr_idx), "n_valid": len(va_idx), "tiers": {}}
        global_cache = {}

        for t in C.TIERS:
            m_tr = tier_tr == t
            m_va = tier_va == t
            idx_tr, idx_va = tr_idx[m_tr], va_idx[m_va]
            if len(idx_va) == 0:
                fold_rows["tiers"][t] = {"n_valid": 0}
                continue

            if len(idx_tr) < cfg.min_tier:
                skipped_tiers += 1
                if "global" not in global_cache:
                    global_cache["global"] = fit_stack(tr.iloc[tr_idx], y[tr_idx], groups[tr_idx], cfg)
                meta, builder, models = global_cache["global"]
                X_va = builder.transform(tr.iloc[idx_va])
                pred = meta.predict(_predict_matrix(models, X_va))
                fallback_rows += len(idx_va)
                fallback_used = True
            else:
                meta, builder, models = fit_stack(tr.iloc[idx_tr], y[tr_idx][m_tr], groups[idx_tr], cfg)
                X_va = builder.transform(tr.iloc[idx_va])
                pred = meta.predict(_predict_matrix(models, X_va))
                fallback_used = False

            oof_pred[idx_va] = pred
            assigned[idx_va] = True
            per_tier_pred[t].extend(pred.tolist())
            per_tier_true[t].extend(y[idx_va].tolist())
            fold_rows["tiers"][t] = {
                "n_train": int(len(idx_tr)), "n_valid": int(len(idx_va)),
                "fallback": fallback_used,
            }

            if test_sum is not None:
                _, _, tier_te = compute_tiers(claim[tr_idx], claim_te)
                m_te = tier_te == t
                if m_te.any():
                    X_te = builder.transform(te.iloc[np.where(m_te)[0]])
                    p_te = meta.predict(_predict_matrix(models, X_te))
                    test_sum[m_te] += p_te
                    test_cnt[m_te] += 1.0

        per_fold.append(fold_rows)
        log(f"[回归] 折 {f + 1}/{cfg.outer_folds} 完成：train={len(tr_idx)} valid={len(va_idx)}")

    if not assigned.all():
        raise AssertionError(f"存在未赋值样本 {int((~assigned).sum())} 行（静默缺失）")
    if not np.isfinite(oof_pred).all():
        raise AssertionError("OOF 预测存在 NaN")

    clipped = business_clip(oof_pred, claim)
    result: Dict[str, object] = {
        "config": asdict(cfg),
        "n_train": int(n),
        "n_features": int(cfg.n_features),
        "metrics_oof_raw": _metrics(y, oof_pred),
        "metrics_oof_clipped": _metrics(y, clipped),
        "per_tier": {
            t: {"n": len(per_tier_true[t]), **_metrics(per_tier_true[t], per_tier_pred[t])}
            for t in C.TIERS if per_tier_true[t]
        },
        "per_fold": per_fold,
        "fallback": {"skipped_tier_count": skipped_tiers, "fallback_rows": fallback_rows},
        "guards": {
            "n_unassigned": int((~assigned).sum()),
            "n_nan": int((~np.isfinite(oof_pred)).sum()),
            "clip_violations": int(((clipped < 0) | (clipped > claim)).sum()),
        },
    }

    if test_sum is not None:
        if (test_cnt == 0).any():
            raise AssertionError(f"测试集存在未覆盖样本 {int((test_cnt == 0).sum())} 行")
        test_pred = np.clip(test_sum / test_cnt, C.CLIP_LOW, claim_te)
        result["test_coverage"] = {"n_test": int(len(te)), "min_votes": float(test_cnt.min())}
        result["test_pred_stats"] = {
            "mean": float(test_pred.mean()), "min": float(test_pred.min()), "max": float(test_pred.max()),
        }
    return result


def save_report(result: Dict[str, object], path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
