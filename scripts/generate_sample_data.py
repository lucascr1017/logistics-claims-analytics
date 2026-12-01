# -*- coding: utf-8 -*-
"""Generate a small **synthetic** dataset that follows the same schema as the
competition feature-engineered tables.

The competition data is NOT included in this repository. This synthetic sample
exists only so that the pipeline can be executed end-to-end on any machine.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sample"

STRING_COLS = {
    "异常原因|abnormal_reason", "进线渠道|source", "商品类型|goods_category",
    "寄件B/C|bc_source", "进线人身份|customer_role",
    "金额层级|amount_tier",
}

TARGET_DERIVED_NUMERIC = [
    "实际赔付金额|payment_real_money", "索赔差额D|claim_gap",
    "相对索赔差额R|relative_overclaim_R", "实际金额_log|actual_log",
    "索赔-实际差额|claim_minus_actual", "相对差额_对实际|rel_gap_over_actual",
]


def header() -> list[tuple[str, str]]:
    train = pd.read_csv(
        Path(__file__).resolve().parents[0] / "schema" / "fe_train_schema.csv",
        header=[0, 1], nrows=0,
    )
    return [(str(a), str(b)) for a, b in train.columns]


def build(n: int, cols: list[tuple[str, str]], rng: np.random.Generator) -> pd.DataFrame:
    names = [f"{a}|{b}" for a, b in cols]
    data = {}
    label = rng.choice([0, 1, 2], size=n, p=[0.90, 0.07, 0.03])
    gap = np.where(label == 0, rng.uniform(0.02, 0.10, n),
                   np.where(label == 1, rng.uniform(0.10, 0.18, n),
                            rng.uniform(0.18, 0.30, n)))
    claim = np.clip(rng.lognormal(6.2, 0.5, n), 50, 5000)
    actual = claim * (1.0 - gap)
    insured = claim * rng.uniform(1.0, 3.0, n)
    start_city = rng.integers(1, 51, n)
    end_city = rng.integers(1, 51, n)

    for (cn, en), name in zip(cols, names):
        if name == "实际赔付金额|payment_real_money":
            data[name] = np.round(actual, 2)
        elif name == "索赔金额|payment_contract_money":
            data[name] = np.round(claim, 2)
        elif name == "索赔差额D|claim_gap":
            data[name] = np.round(actual - claim, 2)
        elif name == "相对索赔差额R|relative_overclaim_R":
            data[name] = (claim - actual) / np.maximum(actual, 1e-6)
        elif name == "实际金额_log|actual_log":
            data[name] = np.log1p(actual)
        elif name == "索赔-实际差额|claim_minus_actual":
            data[name] = np.round(claim - actual, 2)
        elif name == "相对差额_对实际|rel_gap_over_actual":
            data[name] = (claim - actual) / np.maximum(actual, 1e-6)
        elif name == "金额层级|amount_tier":
            q1, q2, q3 = np.percentile(actual, [25, 50, 75])
            data[name] = pd.cut(actual, [-np.inf, q1, q2, q3, np.inf],
                                labels=["L", "M1", "M2", "H"]).astype(str)
        elif name == "运单号|ID":
            data[name] = np.arange(1, n + 1)
        elif name in STRING_COLS:
            pool = {
                "异常原因|abnormal_reason": ["破损", "丢失", "延误", "错发", "其他"],
                "进线渠道|source": ["APP", "电话", "网页", "小程序"],
                "商品类型|goods_category": ["数码", "服饰", "食品", "家电", "其他"],
                "寄件B/C|bc_source": ["B", "C"],
                "进线人身份|customer_role": ["寄件人", "收件人", "其他"],
            }[name]
            data[name] = rng.choice(pool, n)
        elif name in ("始发城市|start_city_id",):
            data[name] = start_city
        elif name in ("目的城市|end_city_id",):
            data[name] = end_city
        elif name == "城市对|city_pair":
            data[name] = [f"{i}-{j}" for i, j in zip(start_city, end_city)]
        elif name == "保价金额|waybill_price_protect_money":
            data[name] = np.round(insured, 2)
        else:
            low = name.lower()
            if any(k in low for k in ("率", "rate", "ratio", "比例")):
                data[name] = rng.uniform(0, 1, n)
            elif any(k in low for k in ("频次", "次数", "freq", "degree", "num", "量")):
                data[name] = rng.integers(0, 60, n).astype(float)
            elif any(k in low for k in ("时长", "diff", "hours", "delay", "超时")):
                data[name] = rng.uniform(0, 120, n)
            elif any(k in low for k in ("log",)):
                data[name] = np.log1p(rng.uniform(1, 2000, n))
            elif any(k in low for k in ("金额", "money", "price", "insured", "claim")):
                data[name] = np.round(rng.uniform(20, 3000, n), 2)
            elif any(k in low for k in ("风险", "score", "均值", "方差", "mean", "std")):
                data[name] = rng.uniform(0, 10, n)
            else:
                data[name] = rng.uniform(0, 50, n)

    df = pd.DataFrame(data)
    df.columns = pd.MultiIndex.from_tuples(cols)
    return df, label


def main() -> None:
    rng = np.random.default_rng(2026)
    schema_dir = ROOT / "data" / "schema"
    train_cols = [(str(a), str(b)) for a, b in pd.read_csv(
        schema_dir / "fe_train_schema.csv", header=[0, 1], nrows=0).columns]
    test_cols = [(str(a), str(b)) for a, b in pd.read_csv(
        schema_dir / "fe_test_schema.csv", header=[0, 1], nrows=0).columns]

    train, label = build(1200, train_cols, rng)
    test, _ = build(300, test_cols, rng)

    (OUT / "feature_engineered").mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT / "feature_engineered" / "train.csv", index=False, encoding="utf-8-sig")
    test.to_csv(OUT / "feature_engineered" / "test.csv", index=False, encoding="utf-8-sig")

    actual = train[("实际赔付金额", "payment_real_money")].to_numpy()
    claim = train[("索赔金额", "payment_contract_money")].to_numpy()
    q1, q2, q3 = np.percentile(actual, [25, 50, 75])
    tier = np.asarray(pd.cut(actual, [-np.inf, q1, q2, q3, np.inf],
                             labels=["L", "M1", "M2", "H"]).astype(str))
    cn = {0: "合理诉求", 1: "诉求偏高", 2: "严重超额"}
    labels = pd.DataFrame({
        "运单号": np.arange(1, len(train) + 1),
        "金额层级": tier,
        "Δ(实际-索赔)": np.round(actual - claim, 2),
        "最终标签_数值": label,
        "最终标签_中文": [cn[int(x)] for x in label],
    })
    labels.to_excel(OUT / "labels" / "q1_labels.xlsx", index=False)

    meta = {
        "note": "SYNTHETIC sample data generated only for demo/testing; NOT competition data.",
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_columns": int(train.shape[1]),
        "test_columns": int(test.shape[1]),
        "label_counts": {cn[int(k)]: int(v) for k, v in pd.Series(label).value_counts().sort_index().items()},
    }
    (OUT / "README.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()
