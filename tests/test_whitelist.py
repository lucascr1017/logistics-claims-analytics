# -*- coding: utf-8 -*-
"""特征白名单/防泄漏测试。"""
import numpy as np
import pytest

from claims_pipeline import config as C, data_io


def test_whitelist_membership(data):
    tr, _, _ = data
    wl = data_io.whitelist_report(tr)
    assert len(C.SAFE_NUMERIC) == 47
    assert set(C.SAFE_NUMERIC).issubset(set(tr.columns))
    assert wl["unknown_numeric_not_whitelisted"] == []
    assert wl["n_target_derived"] == 7          # 6 目标派生 + amount_tier
    assert wl["n_global_te"] == 8
    assert wl["n_route_agg_original"] == 24
    assert wl["n_identifier"] == 2


def test_whitelist_on_test_table(data):
    """附件2 带真实运单号，必须被识别为标识符而不是特征。"""
    _, te, _ = data
    wl = data_io.whitelist_report(te)
    assert "运单号|ID" in wl["excluded"]["identifier"]
    assert wl["n_safe_whitelist"] == 47


def test_whitelist_has_no_forbidden_columns(data):
    tr, _, _ = data
    safe = set(C.SAFE_NUMERIC)
    assert not (safe & C.forbidden_columns())
    assert C.TARGET not in safe
    assert C.CLAIM in safe                       # 索赔金额是合法输入
    assert not any(c.endswith("_te") for c in safe)
    assert not any(C.is_route_agg_col(c) for c in safe)
    assert not (safe & set(C.ID_COLS))


def test_te_and_route_keys_are_clean():
    assert not (set(C.TE_KEYS) & C.forbidden_columns())
    assert not (set(C.ROUTE_KEYS) & C.forbidden_columns())
    assert not (set(C.ROUTE_VALUES) & C.forbidden_columns())


def test_unknown_numeric_column_is_rejected(data):
    tr, _, _ = data
    bad = tr.copy()
    bad["可疑泄漏列|suspicious_score"] = np.arange(len(bad), dtype=float)
    with pytest.raises(RuntimeError):
        data_io.whitelist_report(bad)


def test_target_derived_columns_absent_from_test_table(data):
    _, te, _ = data
    for col in (C.TARGET, "索赔差额D|claim_gap", "实际金额_log|actual_log"):
        assert col not in te.columns
