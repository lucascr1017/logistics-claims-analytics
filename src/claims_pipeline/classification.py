# -*- coding: utf-8 -*-
"""分类：统一 CV 管线（索赔分层 + 折内 SMOTEENN + 分层 XGB + 比例约束后处理）。

修复点：
1. 5 折 StratifiedKFold 同时覆盖「分层 / 层内重采样 / 比例约束」，验证折保持原始分布；
2. 特征工程（目标编码、线路聚合）只在训练折拟合；
3. 预测/概率 NaN 初始化，小样本层与单类层显式回退（全局模型 / 常量概率），断言无静默缺失；
4. 依赖缺失直接抛出（不静默降级），重采样失败只回退该层并写明原因。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import EditedNearestNeighbours
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from . import config as C
from .features import FoldFeatureBuilder, compute_tiers


@dataclass
class ClsConfig:
    outer_folds: int = 5
    n_estimators: int = 300
    min_tier: int = 100
    smooth: float = 20.0
    te_folds: int = 5
    n_jobs: int = C.N_JOBS
    min_reasonable: float = C.MIN_REASONABLE_RATE
    max_severe: float = C.MAX_SEVERE_RATE
    severe_ratio_cap: float = 0.15
    severe_multi_cap: int = 4
    high_ratio_cap: float = 0.20
    high_multi_cap: int = 2


# ---------------- 缓冲区与守卫 ----------------
def init_outputs(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (np.full(n, np.nan, dtype=float),
            np.full((n, 3), np.nan, dtype=float),
            np.zeros(n, dtype=bool))


def assert_complete(pred: np.ndarray, proba: np.ndarray, assigned: np.ndarray, tag: str) -> None:
    if not assigned.all():
        raise AssertionError(f"{tag}: 存在未赋值样本 {int((~assigned).sum())} 行（静默缺失）")
    if not np.isfinite(pred).all():
        raise AssertionError(f"{tag}: 预测含 NaN")
    if not np.isfinite(proba).all():
        raise AssertionError(f"{tag}: 概率含 NaN")
    if np.any(np.abs(proba.sum(axis=1) - 1.0) > 1e-6):
        raise AssertionError(f"{tag}: 概率行未归一")
    if np.any(proba.sum(axis=1) == 0):
        raise AssertionError(f"{tag}: 存在全 0 概率行（静默填 0）")


# ---------------- 重采样 ----------------
def resample_tier(X: np.ndarray, y: np.ndarray, cfg: ClsConfig, tag: str) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """层内 SMOTEENN（限幅）。失败时显式回退并在 info 中写明原因。"""
    vc = {int(k): int(v) for k, v in pd.Series(y).value_counts().items()}
    n = len(y)
    if len(vc) < 2 or min(vc.values()) < 2:
        return X, y, {"resampled": False, "reason": f"类别过少 {vc}", "before": vc}

    target = {}
    if 2 in vc:
        target[2] = max(vc[2], min(int(cfg.severe_ratio_cap * n), int(vc[2] * cfg.severe_multi_cap)))
    if 1 in vc:
        target[1] = max(vc[1], min(int(cfg.high_ratio_cap * n), int(vc[1] * cfg.high_multi_cap)))
    sampling = target or "auto"
    k0 = 1 if min(vc.values()) < 3 else min(5, min(vc.values()) - 1)

    last_err = None
    for k in ([k0, 1] if k0 > 1 else [1]):
        try:
            smote = SMOTE(random_state=C.SEED, k_neighbors=k, sampling_strategy=sampling)
            enn = EditedNearestNeighbours(sampling_strategy="majority", n_neighbors=3)
            Xr, yr = SMOTEENN(smote=smote, enn=enn, random_state=C.SEED).fit_resample(X, y.astype(int))
            after = {int(a): int(b) for a, b in pd.Series(yr).value_counts().items()}
            return np.asarray(Xr, dtype=np.float32), np.asarray(yr, dtype=int), {
                "resampled": True, "k_neighbors": k, "before": vc, "after": after,
            }
        except Exception as exc:  # 显式回退，不静默
            last_err = f"{type(exc).__name__}: {exc}"
    print(f"  [重采样回退] {tag} 跳过 SMOTEENN：{last_err}")
    return X, y, {"resampled": False, "reason": last_err, "before": vc}


# ---------------- 模型 ----------------
def make_clf(cfg: ClsConfig) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=cfg.n_estimators, max_depth=6, learning_rate=0.08,
        subsample=0.9, colsample_bytree=0.8,
        random_state=C.SEED, n_jobs=cfg.n_jobs, tree_method="hist", verbosity=0,
    )


def predict_proba_aligned(model, X: np.ndarray) -> np.ndarray:
    p = np.asarray(model.predict_proba(X), dtype=float)
    out = np.zeros((len(X), 3), dtype=float)
    for j, cls in enumerate(np.asarray(model.classes_).astype(int)):
        out[:, cls] = p[:, j]
    return out


def constant_proba(n: int, cls: int) -> np.ndarray:
    out = np.zeros((n, 3), dtype=float)
    out[:, int(cls)] = 1.0
    return out


# ---------------- 比例约束 ----------------
def enforce_ratios(pred: np.ndarray, proba: np.ndarray,
                   min_reasonable: float = C.MIN_REASONABLE_RATE,
                   max_severe: float = C.MAX_SEVERE_RATE) -> np.ndarray:
    n = len(pred)
    adj = np.asarray(pred).astype(int).copy()
    tol = 1e-9

    max_sev = int(np.floor(max_severe * n + tol))
    sev = np.where(adj == 2)[0]
    if len(sev) > max_sev:
        order = np.argsort(proba[sev, 2])
        adj[sev[order[:len(sev) - max_sev]]] = 1

    min_rea = int(np.ceil(min_reasonable * n - tol))
    rea = np.where(adj == 0)[0]
    if len(rea) < min_rea:
        need = min_rea - len(rea)
        cand1 = np.where(adj == 1)[0]
        if len(cand1):
            take = cand1[np.argsort(proba[cand1, 0])[::-1][:min(need, len(cand1))]]
            adj[take] = 0
            need -= len(take)
        if need > 0:
            cand2 = np.where(adj == 2)[0]
            take = cand2[np.argsort(proba[cand2, 0])[::-1][:min(need, len(cand2))]]
            adj[take] = 0
            need -= len(take)
        if need > 0:
            raise RuntimeError("比例约束不可行：无法满足合理诉求下限")

    rate0 = float((adj == 0).mean())
    rate2 = float((adj == 2).mean())
    if rate0 < min_reasonable - 1e-6 or rate2 > max_severe + 1e-6:
        raise AssertionError(f"比例约束未达标：合理={rate0:.4f} 严重={rate2:.4f}")
    return adj


# ---------------- 指标 ----------------
def _cls_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "severe_f1": float(f1_score(y_true, y_pred, labels=[2], average="macro", zero_division=0)),
        "reasonable_f1": float(f1_score(y_true, y_pred, labels=[0], average="macro", zero_division=0)),
        "high_f1": float(f1_score(y_true, y_pred, labels=[1], average="macro", zero_division=0)),
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def _rates(pred: np.ndarray) -> Dict[str, float]:
    return {C.LABEL_CN[k]: float((pred == k).mean()) for k in range(3)}


def entropy_analysis(proba: np.ndarray, y_true: np.ndarray, pred: np.ndarray) -> Dict[str, object]:
    p = np.clip(proba, 1e-12, 1.0)
    H = -np.sum(p * np.log(p), axis=1)
    maxp = p.max(axis=1)
    bins = [(0.0, 0.3), (0.3, 0.7), (0.7, 1.0), (1.0, 10.0)]
    by_entropy = {}
    for lo, hi in bins:
        m = (H >= lo) & (H < hi)
        by_entropy[f"[{lo},{hi})"] = {
            "n": int(m.sum()),
            "accuracy": float((pred[m] == y_true[m]).mean()) if m.any() else None,
            "share": float(m.mean()),
        }
    conf_bins = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]
    by_conf = {}
    for lo, hi in conf_bins:
        m = (maxp >= lo) & (maxp < hi)
        by_conf[f"[{lo},{hi})"] = {
            "n": int(m.sum()),
            "accuracy": float((pred[m] == y_true[m]).mean()) if m.any() else None,
        }
    return {
        "mean_entropy": float(H.mean()),
        "high_uncertainty_rate_gt1": float((H > 1.0).mean()),
        "mean_max_prob": float(maxp.mean()),
        "accuracy_by_entropy": by_entropy,
        "accuracy_by_max_prob": by_conf,
    }


# ---------------- 主流程 ----------------
def run(tr: pd.DataFrame, y: np.ndarray, cfg: Optional[ClsConfig] = None, log=print) -> Dict[str, object]:
    cfg = cfg or ClsConfig()
    y = np.asarray(y, dtype=int)
    claim = pd.to_numeric(tr[C.CLAIM], errors="coerce").values.astype(float)
    n = len(tr)

    pred_before, proba_all, assigned = init_outputs(n)
    pred_after = np.full(n, np.nan, dtype=float)
    per_fold: List[Dict] = []
    smote_log: List[Dict] = []

    skf = StratifiedKFold(n_splits=cfg.outer_folds, shuffle=True, random_state=C.SEED)
    for f, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(n), y)):
        builder = FoldFeatureBuilder(task="multiclass", n_classes=3,
                                     oof_splits=cfg.te_folds, smooth=cfg.smooth)
        X_tr = builder.fit_transform(tr.iloc[tr_idx], y[tr_idx])
        X_va = builder.transform(tr.iloc[va_idx])

        _, tier_tr, tier_va = compute_tiers(claim[tr_idx], claim[va_idx])

        global_model = make_clf(cfg)
        global_model.fit(X_tr, y[tr_idx])

        prob = np.full((len(va_idx), 3), np.nan, dtype=float)
        pred = np.full(len(va_idx), np.nan, dtype=float)
        done = np.zeros(len(va_idx), dtype=bool)
        tiers_info: Dict[str, Dict] = {}

        for t in C.TIERS:
            m_tr = tier_tr == t
            m_va = tier_va == t
            if not m_va.any():
                tiers_info[t] = {"n_valid": 0}
                continue
            idx_va = np.where(m_va)[0]
            n_tr_t = int(m_tr.sum())
            if n_tr_t < cfg.min_tier:
                pp = predict_proba_aligned(global_model, X_va[idx_va])
                tiers_info[t] = {"n_train": n_tr_t, "n_valid": len(idx_va), "fallback": "global_model"}
            else:
                Xr, yr, info = resample_tier(X_tr[m_tr], y[tr_idx][m_tr], cfg, f"fold{f + 1}-{t}")
                smote_log.append({"fold": f + 1, "tier": t, **info})
                classes = np.unique(yr)
                if len(classes) == 1:
                    pp = constant_proba(len(idx_va), int(classes[0]))
                    tiers_info[t] = {"n_train": n_tr_t, "n_valid": len(idx_va),
                                     "fallback": f"constant_class_{int(classes[0])}", **info}
                else:
                    model = make_clf(cfg)
                    model.fit(Xr, yr)
                    pp = predict_proba_aligned(model, X_va[idx_va])
                    tiers_info[t] = {"n_train": n_tr_t, "n_valid": len(idx_va),
                                     "fallback": None, **info}
            prob[idx_va] = pp
            pred[idx_va] = pp.argmax(axis=1)
            done[idx_va] = True

        assert_complete(pred, prob, done, f"fold{f + 1}")

        adj = enforce_ratios(pred, prob, cfg.min_reasonable, cfg.max_severe)

        pred_before[va_idx] = pred
        proba_all[va_idx] = prob
        pred_after[va_idx] = adj
        assigned[va_idx] = True

        paper = {
            "fold": f + 1,
            "n_train": int(len(tr_idx)),
            "n_valid": int(len(va_idx)),
            "tiers": tiers_info,
            "before": {**_cls_metrics(y[va_idx], pred.astype(int)), "rates": _rates(pred.astype(int))},
            "after": {**_cls_metrics(y[va_idx], adj), "rates": _rates(adj)},
        }
        per_fold.append(paper)
        log(f"[分类] 折 {f + 1}/{cfg.outer_folds}: Acc(before)={paper['before']['accuracy']:.4f} "
            f"→ Acc(after)={paper['after']['accuracy']:.4f}")

    assert_complete(pred_before, proba_all, assigned, "pooled")
    yb = pred_before.astype(int)
    ya = pred_after.astype(int)

    result: Dict[str, object] = {
        "config": asdict(cfg),
        "n_train": n,
        "label_counts": {C.LABEL_CN[int(k)]: int(v) for k, v in pd.Series(y).value_counts().sort_index().items()},
        "metrics_before": _cls_metrics(y, yb),
        "metrics_after": _cls_metrics(y, ya),
        "rates_before": _rates(yb),
        "rates_after": _rates(ya),
        "per_fold": per_fold,
        "entropy": entropy_analysis(proba_all, y, yb),
        "smote_log": smote_log,
        "guards": {
            "n_unassigned": int((~assigned).sum()),
            "n_nan_pred": int((~np.isfinite(pred_before)).sum()),
            "n_nan_proba": int((~np.isfinite(proba_all)).sum()),
            "max_prob_sum_dev": float(np.abs(proba_all.sum(axis=1) - 1.0).max()),
            "severe_cap_ok": bool(float((ya == 2).mean()) <= cfg.max_severe + 1e-6),
            "reasonable_floor_ok": bool(float((ya == 0).mean()) >= cfg.min_reasonable - 1e-6),
        },
    }
    return result


def save_report(result: Dict[str, object], path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
