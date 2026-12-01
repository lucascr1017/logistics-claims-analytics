# -*- coding: utf-8 -*-
"""管线守卫测试：NaN 初始化、无静默填 0、业务裁剪、比例约束、早停隔离、端到端冒烟。"""
import numpy as np
import pytest

from claims_pipeline import config as C, data_io
from claims_pipeline import classification as Q
from claims_pipeline import stacking_regression as R
from claims_pipeline.features import assert_disjoint, carve_holdout


# ---------------- 缓冲区 ----------------
def test_init_outputs_are_nan():
    pred, proba, done = Q.init_outputs(10)
    assert np.isnan(pred).all()
    assert np.isnan(proba).all()
    assert not done.any()


def test_assert_complete_catches_unassigned():
    pred, proba, done = Q.init_outputs(5)
    with pytest.raises(AssertionError):
        Q.assert_complete(pred, proba, done, "t")
    pred[:4] = 0.0
    proba[:4] = np.array([1.0, 0.0, 0.0])
    done[:4] = True
    with pytest.raises(AssertionError):
        Q.assert_complete(pred, proba, done, "t")


def test_assert_complete_catches_zero_proba():
    n = 3
    pred = np.zeros(n)
    proba = np.zeros((n, 3))
    done = np.ones(n, dtype=bool)
    with pytest.raises(AssertionError):
        Q.assert_complete(pred, proba, done, "t")


def test_constant_proba_and_alignment():
    p = Q.constant_proba(4, 2)
    assert p.shape == (4, 3)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.all(p[:, 2] == 1.0)


# ---------------- 业务裁剪 ----------------
def test_business_clip_bounds():
    pred = np.array([-5.0, 0.0, 10.0, 100.0, np.nan])
    claim = np.array([50.0, 0.0, 5.0, 200.0, np.nan])
    out = R.business_clip(pred, claim)
    assert out[0] == 0.0 and out[1] == 0.0
    assert out[2] == 5.0
    assert out[3] == 100.0
    assert np.isnan(out[4])          # 输入 NaN 不在本函数治理范围，但不得凭空造 0


def test_clip_never_exceeds_claim(data):
    tr, _, _ = data
    claim = np.asarray(tr[C.CLAIM].values, dtype=float)
    pred = np.full(len(claim), 1e7)
    out = R.business_clip(pred, claim)
    assert (out <= claim + 1e-9).all()
    assert (out >= 0).all()


# ---------------- 比例约束 ----------------
def test_enforce_ratios_meets_bounds():
    n = 2000
    # 初始：合理 1600 / 偏高 0 / 严重 400；约束后应变为 合理≥1700、严重≤60
    pred = np.zeros(n, dtype=int)
    proba = np.tile([0.8, 0.15, 0.05], (n, 1))
    pred[:400] = 2
    proba[:400] = [0.05, 0.15, 0.80]
    adj = Q.enforce_ratios(pred, proba, 0.85, 0.03)
    assert set(np.unique(adj)) <= {0, 1, 2}
    assert float((adj == 0).mean()) >= 0.85 - 1e-6
    assert float((adj == 2).mean()) <= 0.03 + 1e-6
    assert not np.isnan(adj).any()


def test_enforce_ratios_no_change_when_satisfied():
    n = 100
    pred = np.zeros(n, dtype=int)
    proba = np.tile([0.9, 0.05, 0.05], (n, 1))
    pred[:2] = 2
    adj = Q.enforce_ratios(pred, proba, 0.85, 0.03)
    assert np.array_equal(adj, pred)


# ---------------- 早停隔离 ----------------
def test_carve_holdout_is_subset_and_small():
    idx = carve_holdout(1000, 0.12, seed=42)
    assert idx.min() >= 0 and idx.max() < 1000
    assert 0 < len(idx) < 1000
    assert len(np.unique(idx)) == len(idx)


def test_assert_disjoint_detects_overlap():
    fit = np.arange(80)
    es = np.array([1, 2, 3])
    assert_disjoint(fit, es, np.arange(80, 100))       # 合法：评估折与早停子集不相交
    with pytest.raises(AssertionError):
        assert_disjoint(fit, es, np.array([1, 90]))    # 评估折包含早停样本 → 泄漏
    with pytest.raises(AssertionError):
        assert_disjoint(fit, np.array([100, 101]), np.arange(80, 200))  # 早停样本不在训练折


# ---------------- 端到端冒烟 ----------------
def _subset(frame, n=600, seed=0):
    rng = np.random.RandomState(seed)
    idx = np.sort(rng.choice(len(frame), size=n, replace=False))
    return frame.iloc[idx].reset_index(drop=True), idx


def test_tiny_regression_end_to_end(data):
    tr, _, _ = data
    sub, _ = _subset(tr, 600)
    cfg = R.RegConfig(outer_folds=2, inner_folds=2, n_estimators=5, es_rounds=3,
                      min_tier=30, te_folds=2)
    out = R.run(sub, cfg, log=lambda *_: None)
    assert out["guards"]["n_unassigned"] == 0
    assert out["guards"]["n_nan"] == 0
    assert out["guards"]["clip_violations"] == 0
    assert out["n_features"] == 79                  # 47 白名单 + 8 TE + 24 线路聚合
    assert out["fallback"]["fallback_rows"] == 0
    assert np.isfinite(out["metrics_oof_clipped"]["MAE"])


def test_tiny_regression_forced_fallback(data):
    """分层样本不足 → 必须显式回退全局模型，不得留 0/NaN。"""
    tr, _, _ = data
    sub, _ = _subset(tr, 500)
    cfg = R.RegConfig(outer_folds=2, inner_folds=2, n_estimators=5, es_rounds=3,
                      min_tier=10000, te_folds=2)
    out = R.run(sub, cfg, log=lambda *_: None)
    assert out["fallback"]["skipped_tier_count"] == 8      # 2 折 × 4 层
    assert out["fallback"]["fallback_rows"] == len(sub)
    assert out["guards"]["n_unassigned"] == 0
    assert out["guards"]["n_nan"] == 0


def test_tiny_classification_end_to_end(data, labels):
    tr, _, _ = data
    sub, idx = _subset(tr, 600)
    y = labels[idx]
    cfg = Q.ClsConfig(outer_folds=2, n_estimators=5, min_tier=30, te_folds=2)
    out = Q.run(sub, y, cfg, log=lambda *_: None)
    assert out["guards"]["n_unassigned"] == 0
    assert out["guards"]["n_nan_pred"] == 0
    assert out["guards"]["n_nan_proba"] == 0
    assert out["guards"]["max_prob_sum_dev"] < 1e-6
    assert out["rates_after"]["合理诉求"] >= 0.85 - 1e-6
    assert out["rates_after"]["严重超额"] <= 0.03 + 1e-6
    assert set(out["per_fold"][0]["tiers"]) <= set(C.TIERS)


def test_tiny_classification_forced_fallback(data, labels):
    tr, _, _ = data
    sub, idx = _subset(tr, 500)
    y = labels[idx]
    cfg = Q.ClsConfig(outer_folds=2, n_estimators=5, min_tier=10000, te_folds=2)
    out = Q.run(sub, y, cfg, log=lambda *_: None)
    fallback_flags = [t.get("fallback") for f in out["per_fold"] for t in f["tiers"].values() if t]
    assert any(f == "global_model" for f in fallback_flags)
    assert out["guards"]["n_unassigned"] == 0
    assert out["guards"]["n_nan_pred"] == 0
