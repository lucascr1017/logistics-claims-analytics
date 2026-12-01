# -*- coding: utf-8 -*-
"""数据读取、标签对齐与白名单校验（全部只读）。"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from . import config as C


# ---------------- 读取 ----------------
def read_dual(path) -> pd.DataFrame:
    """读取“中文/英文”双表头表，列名扁平化为 '中文|英文'。"""
    if str(path).lower().endswith(".csv"):
        raw = pd.read_csv(path, header=[0, 1], low_memory=False)
    else:
        raw = pd.read_excel(path, header=[0, 1])
    df = raw.copy()
    df.columns = [f"{str(a).strip()}|{str(b).strip()}" for a, b in raw.columns]
    return df.reset_index(drop=True)


def load_fe() -> Tuple[pd.DataFrame, pd.DataFrame]:
    tr = read_dual(C.FE_TRAIN)
    te = read_dual(C.FE_TEST)
    for name, df in (("附件1", tr), ("附件2", te)):
        missing = [c for c in (C.SAFE_NUMERIC + C.TE_KEYS + C.ROUTE_KEYS + C.ROUTE_VALUES + (C.CLAIM,))
                   if c not in df.columns]
        if missing:
            raise RuntimeError(f"{name} 缺少必需列: {missing}")
    return tr, te


def load_q1() -> pd.DataFrame:
    q1 = pd.read_excel(C.Q1_XLSX)
    need = ["金额层级", "Δ(实际-索赔)", "最终标签_数值"]
    missing = [c for c in need if c not in q1.columns]
    if missing:
        raise RuntimeError(f"问题1结果缺少列: {missing}")
    return q1.reset_index(drop=True)


# ---------------- 白名单 ----------------
def is_identifier_column(col) -> bool:
    s = str(col)
    low = s.lower()
    if s in C.ID_COLS:
        return True
    if "运单号" in s or "运单编号" in s:
        return True
    return low.split("|")[-1] in ("id", "waybill_no", "waybill_id")


def whitelist_report(df: pd.DataFrame) -> Dict[str, object]:
    cols = list(df.columns)
    num = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    kept = [c for c in cols if c in set(C.SAFE_NUMERIC)]
    target_derived = [c for c in cols if c in C.TARGET_DERIVED]
    global_te = [c for c in cols if c in C.GLOBAL_TE_COLS]
    route_agg = sorted({c for c in cols if C.is_route_agg_col(c)})
    identifiers = [c for c in cols if is_identifier_column(c)]
    excluded_sets = set(target_derived) | set(global_te) | set(route_agg) | set(identifiers)

    unknown_numeric = [c for c in num if c not in set(C.SAFE_NUMERIC) and c not in excluded_sets]
    report = {
        "n_columns": len(cols),
        "n_numeric": len(num),
        "n_safe_whitelist": len(kept),
        "n_target_derived": len(target_derived),
        "n_global_te": len(global_te),
        "n_route_agg_original": len(route_agg),
        "n_identifier": len(identifiers),
        "safe_whitelist": kept,
        "excluded": {
            "target_derived": target_derived,
            "global_te": global_te,
            "route_agg_original": route_agg,
            "identifier": identifiers,
        },
        "unknown_numeric_not_whitelisted": unknown_numeric,
    }
    if unknown_numeric:
        raise RuntimeError(f"存在未列入白名单的数值列（需显式处置）: {unknown_numeric}")
    if set(kept) & C.forbidden_columns():
        raise RuntimeError("白名单混入了禁止列")
    return report


# ---------------- 标签对齐 ----------------
WAYBILL_PATTERNS = ("运单号", "运单编号", "waybill_no", "waybill_id", "waybillno")


def has_real_waybill_column(columns) -> bool:
    """严格判定：只有真正的运单号列才算（'waybill_price_protect_money' 之类不算）。"""
    for c in columns:
        low = str(c).lower()
        if str(c).strip() == "运单号" or low in ("waybill", "waybill_no", "waybill_id", "waybillno"):
            return True
        if any(p in low for p in ("运单号", "运单编号")):
            return True
    return False


def verify_alignment(tr: pd.DataFrame, q1: pd.DataFrame) -> Dict[str, object]:
    """两表无真实运单号，改用 Δ(实际-索赔) + 金额层级 的逐行一致性断言确认对齐。"""
    has_waybill = has_real_waybill_column(tr.columns)
    n_tr, n_q1 = len(tr), len(q1)

    delta_calc = (pd.to_numeric(tr[C.TARGET], errors="coerce")
                  - pd.to_numeric(tr[C.CLAIM], errors="coerce")).values.astype(float)
    delta_q1 = pd.to_numeric(q1["Δ(实际-索赔)"], errors="coerce").values.astype(float)
    if n_tr != n_q1:
        raise RuntimeError(f"行数不一致：附件1 {n_tr} vs 问题1 {n_q1}，禁止按行拼接")

    ok_delta = np.isclose(delta_calc, delta_q1, atol=0.05, rtol=1e-9, equal_nan=False)
    delta_rate = float(ok_delta.mean())

    actual = pd.to_numeric(tr[C.TARGET], errors="coerce").values.astype(float)
    q = np.nanpercentile(actual, list(C.QUANTILES))
    tier_idx = np.clip(np.searchsorted(q, actual, side="left"), 0, 3)
    # 问题1 的层级标签为 L/M1/M2/H，与本管线 T1..T4 同序，按序号比对
    q1_map = {"L": 0, "M1": 1, "M2": 2, "H": 3}
    tier_q1 = q1["金额层级"].astype(str).map(q1_map).values
    tier_rate = float((tier_idx == tier_q1).mean()) if np.all(pd.notna(tier_q1)) else 0.0

    labels = pd.to_numeric(q1["最终标签_数值"], errors="coerce")
    label_nan = int(labels.isna().sum())
    label_counts = {int(k): int(v) for k, v in labels.value_counts().sort_index().items()}
    q1_waybill_unique = bool(q1["运单号"].is_unique) if "运单号" in q1.columns else None

    report = {
        "has_real_waybill_in_attachment1": has_waybill,
        "q1_waybill_unique": q1_waybill_unique,
        "join_method": "delta_assertion" if not has_waybill else "waybill",
        "n_train": int(n_tr),
        "n_q1": int(n_q1),
        "delta_match_rate": delta_rate,
        "tier_match_rate": tier_rate,
        "label_nan": label_nan,
        "label_counts": label_counts,
        "claim_quartiles_from_attachment1": [float(x) for x in q],
        "ok": bool(delta_rate == 1.0 and tier_rate == 1.0 and label_nan == 0 and n_tr == n_q1),
    }
    if not report["ok"]:
        raise RuntimeError(f"标签对齐校验失败: {report}")
    return report


def load_all() -> Dict[str, object]:
    tr, te = load_fe()
    q1 = load_q1()
    align = verify_alignment(tr, q1)
    wl = whitelist_report(tr)
    return {"train": tr, "test": te, "q1": q1, "alignment": align, "whitelist": wl}


def labels_from_q1(q1: pd.DataFrame) -> np.ndarray:
    return pd.to_numeric(q1["最终标签_数值"], errors="coerce").astype(int).values
