# -*- coding: utf-8 -*-
"""标签对齐与数据契约测试。"""
import numpy as np
import pandas as pd
import pytest

from claims_pipeline import config as C, data_io


def test_alignment_is_strict(data):
    tr, _, q1 = data
    rep = data_io.verify_alignment(tr, q1)
    assert rep["ok"] is True
    assert rep["n_train"] == rep["n_q1"] == len(tr)
    expected = {int(k): int(v) for k, v in q1["最终标签_数值"].value_counts().sort_index().items()}
    assert rep["delta_match_rate"] == 1.0
    assert rep["tier_match_rate"] == 1.0
    assert rep["label_nan"] == 0
    assert rep["label_counts"] == expected


def test_waybill_asymmetry(data):
    """附件2 有真实唯一运单号；附件1 没有；问题1 的“运单号”不唯一，不能当连接键。"""
    tr, te, q1 = data
    assert data_io.has_real_waybill_column(tr.columns) is False
    assert data_io.has_real_waybill_column(te.columns) is True
    assert te["运单号|ID"].is_unique
    # In the real competition data Q1's "运单号" is not a joinable key, so the
    # pipeline always aligns by the delta assertion instead of joining by ID.
    rep = data_io.verify_alignment(tr, q1)
    assert rep["join_method"] == "delta_assertion"


def test_guards_on_length_mismatch(data):
    tr, _, q1 = data
    with pytest.raises(RuntimeError):
        data_io.verify_alignment(tr.iloc[:-1], q1)


def test_guards_on_delta_mismatch(data):
    tr, _, q1 = data
    q1_bad = q1.copy()
    q1_bad.loc[0, "Δ(实际-索赔)"] = float(q1_bad.loc[0, "Δ(实际-索赔)"]) + 10000.0
    with pytest.raises(RuntimeError):
        data_io.verify_alignment(tr, q1_bad)


def test_labels_are_valid_class_ids(data, labels):
    tr, _, _ = data
    assert labels.dtype.kind in ("i", "u")
    assert set(np.unique(labels)).issubset({0, 1, 2})
    assert len(labels) == len(tr)
