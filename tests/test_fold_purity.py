# -*- coding: utf-8 -*-
"""折纯度测试：目标编码 / 线路聚合 / 特征 builder 不得触碰评估折标签。"""
import numpy as np
import pandas as pd

from claims_pipeline import config as C
from claims_pipeline.features import (
    FoldFeatureBuilder, RouteAggregator, SmoothedTargetEncoder, compute_tiers,
)


def test_te_excludes_own_label():
    """单行类别的编码不能包含该行自身的极端标签。"""
    df = pd.DataFrame({"k": ["A"] * 99 + ["Z"]})
    y = np.r_[np.zeros(99), 10000.0]
    enc = SmoothedTargetEncoder(("k",), smooth=20.0, n_splits=5, seed=1).fit_transform(df, y)
    val_z = float(enc.iloc[-1, 0])
    # 若把自身标签算进去，会接近 (10000+20*mean)/(1+20) ≈ 476
    assert val_z < 50.0, f"自身标签参与了编码: {val_z}"


def test_te_unseen_category_maps_to_train_mean():
    train = pd.DataFrame({"k": ["A", "A", "B", "B"]})
    y = np.array([10.0, 30.0, 50.0, 70.0])
    enc = SmoothedTargetEncoder(("k",), smooth=1.0, n_splits=2, seed=0)
    enc.fit_transform(train, y)
    out = enc.transform(pd.DataFrame({"k": ["Z", "W"]}))
    assert out.shape == (2, 1)
    assert np.allclose(out.iloc[:, 0].values, out.iloc[0, 0])
    assert abs(float(out.iloc[0, 0]) - float(np.mean(y))) < 1.0


def test_route_agg_excludes_self():
    df = pd.DataFrame({
        "城市对|city_pair": ["A", "A", "A"],
        "始发城市|start_city_id": ["S", "S", "S"],
        "目的城市|end_city_id": ["E", "E", "E"],
        "索赔金额|payment_contract_money": [10.0, 20.0, 30.0],
        "保价金额|waybill_price_protect_money": [1.0, 1.0, 1.0],
        "始发网点万单理赔率|start_node_accident_rate": [0.1, 0.1, 0.1],
        "目的网点万单理赔率|end_node_accident_rate": [0.2, 0.2, 0.2],
    })
    agg = RouteAggregator(oof_splits=3, seed=0).fit_transform(df)
    col = "城市对|city_pair__索赔金额|payment_contract_money__mean"
    assert col in agg.columns
    # 每折只有 1 行 → 该行的均值只能来自另外两行
    assert np.allclose(np.sort(agg[col].values), np.array([15.0, 20.0, 25.0]))


def test_builder_transform_ignores_target_column(data, labels):
    tr, _, _ = data
    sub = tr.iloc[:400].reset_index(drop=True)
    builder = FoldFeatureBuilder(oof_splits=2, smooth=20.0)
    builder.fit_transform(sub, tr[C.TARGET].values[:400])

    valid = sub.iloc[:50].copy()
    base = builder.transform(valid)

    tampered = valid.copy()
    tampered[C.TARGET] = tampered[C.TARGET].astype(float) + 1e6
    changed = builder.transform(tampered)
    assert np.array_equal(base, changed), "transform 不应读取评估折标签"


def test_builder_does_not_use_validation_categories(data):
    """验证折独有的类别必须回落到训练折均值，而不是用到自身。"""
    tr, _, _ = data
    sub = tr.iloc[:500].reset_index(drop=True).copy()
    key = "商品类型|goods_category"
    sub[key] = "TRAIN_CAT"
    builder = FoldFeatureBuilder(oof_splits=2, smooth=20.0)
    builder.fit_transform(sub, tr[C.TARGET].values[:500])

    valid = sub.iloc[:20].copy()
    valid[key] = "ONLY_VALID_CAT"
    valid[C.TARGET] = 1e9
    X = builder.transform(valid)
    idx = builder.columns_.index(f"{key}__te")
    assert np.all(X[:, idx] < 1e6), "验证折独有类别被自身标签污染"


def test_tiers_use_train_thresholds_only():
    claim_train = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0])
    claim_eval = np.array([0.0, 1000.0, 25.0, 75.0])
    q, tier_train, tier_eval = compute_tiers(claim_train, claim_eval)
    assert np.all(q == np.percentile(claim_train, [25, 50, 75]))
    # 评估集极端值不改变阈值
    q2, _, _ = compute_tiers(claim_train, np.array([-1e9, 1e9]))
    assert np.array_equal(q, q2)
    assert tier_eval.shape == claim_eval.shape
    assert set(tier_eval) <= set(C.TIERS)
