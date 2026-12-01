# -*- coding: utf-8 -*-
"""折内（fold-safe）特征构造。

核心原则：
1. 目标编码（平滑）与线路聚合统计只在**当前训练折**上拟合；
2. 训练行自身的编码使用折内 OOF（不含本行标签），避免自包含；
3. 验证折/测试集只用训练折得到的映射，类别未见过时回落到训练折全局均值/先验。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from . import config as C


def _as_str(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).astype(str).fillna("NA").values


class SmoothedTargetEncoder:
    """带平滑的目标编码。

    continuous: enc = (sum + m * gmean) / (count + m)
    multiclass: enc_c = (sum_c + m * prior_c) / (count + m)，每类一列
    """

    def __init__(
        self,
        keys: Sequence[str],
        smooth: float = 20.0,
        n_splits: int = 5,
        seed: int = C.SEED,
        task: str = "continuous",
        n_classes: int = 3,
    ):
        assert task in ("continuous", "multiclass")
        self.keys = tuple(keys)
        self.smooth = float(smooth)
        self.n_splits = int(max(2, n_splits))
        self.seed = int(seed)
        self.task = task
        self.n_classes = int(n_classes)
        self.columns_: List[str] = []

    # ---------- 单键映射 ----------
    def _fit_key(self, cats: np.ndarray, y: np.ndarray):
        if self.task == "continuous":
            d = pd.DataFrame({"c": cats, "y": y.astype(float)})
            g = d.groupby("c")["y"].agg(["sum", "count"])
            gmean = float(np.mean(y)) if len(y) else 0.0
            mp = (g["sum"] + self.smooth * gmean) / (g["count"] + self.smooth)
            return mp, gmean

        d = pd.DataFrame({"c": cats})
        for k in range(self.n_classes):
            d[f"y{k}"] = (y == k).astype(float)
        cols = [f"y{k}" for k in range(self.n_classes)]
        g = d.groupby("c")[cols].sum()
        cnt = d.groupby("c").size()
        prior = np.array([(y == k).mean() if len(y) else 1.0 / self.n_classes
                          for k in range(self.n_classes)], dtype=float)
        enc = (g.values + self.smooth * prior[None, :]) / (cnt.values[:, None] + self.smooth)
        return pd.DataFrame(enc, index=g.index, columns=[f"c{k}" for k in range(self.n_classes)]), prior

    def _apply_key(self, cats: np.ndarray, fitted) -> np.ndarray:
        if self.task == "continuous":
            mp, gmean = fitted
            return pd.Series(cats).map(mp).fillna(gmean).values.astype(float)
        df_map, prior = fitted
        out = np.empty((len(cats), self.n_classes), dtype=float)
        ser = pd.Series(cats)
        for k in range(self.n_classes):
            col = df_map[f"c{k}"]
            out[:, k] = ser.map(col).fillna(prior[k]).values
        return out

    # ---------- 对外接口 ----------
    def fit_transform(self, df: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        y = np.asarray(y)
        n = len(df)
        out = {}
        cats_all = {k: _as_str(df[k].values) for k in self.keys}
        self._fitted = {}
        for k in self.keys:
            fitted = self._fit_key(cats_all[k], y)
            self._fitted[k] = fitted
            if self.task == "continuous":
                name = f"{k}__te"
                out[name] = np.full(n, np.nan, dtype=float)
            else:
                for c in range(self.n_classes):
                    out[f"{k}__te{c}"] = np.full(n, np.nan, dtype=float)

        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
        for tr, va in kf.split(np.arange(n)):
            for k in self.keys:
                fitted = self._fit_key(cats_all[k][tr], y[tr])
                enc = self._apply_key(cats_all[k][va], fitted)
                if self.task == "continuous":
                    out[f"{k}__te"][va] = enc
                else:
                    for c in range(self.n_classes):
                        out[f"{k}__te{c}"][va] = enc[:, c]

        res = pd.DataFrame(out, index=df.index)
        self.columns_ = list(res.columns)
        if not np.isfinite(res.values).all():
            bad = res.columns[~np.isfinite(res.values).all(axis=0)].tolist()
            raise RuntimeError(f"目标编码出现非有限值: {bad}")
        return res

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        assert hasattr(self, "_fitted"), "必须先 fit_transform"
        out = {}
        for k in self.keys:
            cats = _as_str(df[k].values)
            enc = self._apply_key(cats, self._fitted[k])
            if self.task == "continuous":
                out[f"{k}__te"] = enc
            else:
                for c in range(self.n_classes):
                    out[f"{k}__te{c}"] = enc[:, c]
        res = pd.DataFrame(out, index=df.index)
        if not np.isfinite(res.values).all():
            raise RuntimeError("目标编码 transform 出现非有限值")
        return res


class RouteAggregator:
    """线路聚合（mean/std）。训练行用折内 OOF（排除本行），验证/测试用训练折映射。"""

    def __init__(
        self,
        keys: Sequence[str] = C.ROUTE_KEYS,
        values: Sequence[str] = C.ROUTE_VALUES,
        oof_splits: int = 5,
        seed: int = C.SEED,
    ):
        self.keys = tuple(keys)
        self.values = tuple(values)
        self.oof_splits = int(max(2, oof_splits))
        self.seed = int(seed)
        self.columns_: List[str] = []

    def _agg(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        maps = {}
        for key in self.keys:
            tmp = pd.DataFrame({"k": _as_str(df[key].values)})
            for v in self.values:
                tmp[v] = pd.to_numeric(df[v], errors="coerce").values
            g = tmp.groupby("k")[list(self.values)].agg(["mean", "std"])
            maps[key] = g
        return maps

    def _apply(self, maps: Dict[str, pd.DataFrame], glob: Dict[str, Tuple[float, float]],
               idx: np.ndarray, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        out = {}
        for key in self.keys:
            k = pd.Series(_as_str(df[key].values))
            g = maps[key]
            for v in self.values:
                mu = k.map(g[(v, "mean")]).fillna(glob[v][0]).values.astype(float)
                sd = k.map(g[(v, "std")]).fillna(glob[v][1]).values.astype(float)
                out[f"{key}__{v}__mean"] = mu
                out[f"{key}__{v}__std"] = sd
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        out: Dict[str, np.ndarray] = {}
        for key in self.keys:
            for v in self.values:
                out[f"{key}__{v}__mean"] = np.full(n, np.nan)
                out[f"{key}__{v}__std"] = np.full(n, np.nan)

        glob = {}
        for v in self.values:
            s = pd.to_numeric(df[v], errors="coerce")
            glob[v] = (float(s.mean()), float(s.std(ddof=1)) if s.notna().sum() > 1 else 0.0)
        self._glob = glob

        kf = KFold(n_splits=self.oof_splits, shuffle=True, random_state=self.seed)
        for tr, va in kf.split(np.arange(n)):
            maps = self._agg(df.iloc[tr])
            part = self._apply(maps, glob, va, df.iloc[va])
            for col, vals in part.items():
                out[col][va] = vals

        res = pd.DataFrame(out, index=df.index)
        self._maps = self._agg(df)
        self.columns_ = list(res.columns)
        if not np.isfinite(res.values).all():
            raise RuntimeError("线路聚合 OOF 出现非有限值")
        return res

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        assert hasattr(self, "_maps"), "必须先 fit_transform"
        res = pd.DataFrame(
            self._apply(self._maps, self._glob, np.arange(len(df)), df),
            index=df.index,
        )
        if not np.isfinite(res.values).all():
            raise RuntimeError("线路聚合 transform 出现非有限值")
        return res


class FoldFeatureBuilder:
    """在给定训练折上拟合全部预处理，再 transform 验证折/测试集。"""

    def __init__(
        self,
        task: str = "continuous",
        n_classes: int = 3,
        smooth: float = 20.0,
        oof_splits: int = 5,
        seed: int = C.SEED,
        use_te: bool = True,
        use_route: bool = True,
        scale: bool = False,
    ):
        self.task = task
        self.n_classes = n_classes
        self.smooth = smooth
        self.oof_splits = oof_splits
        self.seed = seed
        self.use_te = use_te
        self.use_route = use_route
        self.scale = scale

    def _numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        Xn = df[list(C.SAFE_NUMERIC)].apply(pd.to_numeric, errors="coerce")
        return Xn

    def fit_transform(self, df: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        Xn = self._numeric(df)
        self.median_ = Xn.median(numeric_only=True)
        self.median_ = self.median_.fillna(0.0)
        blocks = [Xn.fillna(self.median_).values.astype(float)]
        self.columns_ = list(C.SAFE_NUMERIC)

        if self.use_te:
            self.encoder_ = SmoothedTargetEncoder(
                C.TE_KEYS, smooth=self.smooth, n_splits=self.oof_splits,
                seed=self.seed, task=self.task, n_classes=self.n_classes,
            )
            te = self.encoder_.fit_transform(df, np.asarray(y))
            blocks.append(te.values.astype(float))
            self.columns_ += list(te.columns)

        if self.use_route:
            self.aggregator_ = RouteAggregator(oof_splits=self.oof_splits, seed=self.seed)
            agg = self.aggregator_.fit_transform(df)
            blocks.append(agg.values.astype(float))
            self.columns_ += list(agg.columns)

        X = np.hstack(blocks).astype(np.float32)
        self.scaler_ = StandardScaler().fit(X) if self.scale else None
        if self.scaler_ is not None:
            X = self.scaler_.transform(X).astype(np.float32)
        assert_finite(X, "FoldFeatureBuilder.fit_transform")
        return X

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        Xn = self._numeric(df)
        blocks = [Xn.fillna(self.median_).fillna(0.0).values.astype(float)]
        if self.use_te:
            blocks.append(self.encoder_.transform(df).values.astype(float))
        if self.use_route:
            blocks.append(self.aggregator_.transform(df).values.astype(float))
        X = np.hstack(blocks).astype(np.float32)
        if self.scaler_ is not None:
            X = self.scaler_.transform(X).astype(np.float32)
        assert_finite(X, "FoldFeatureBuilder.transform")
        return X


# ---------------- 工具 ----------------
def assert_finite(X: np.ndarray, tag: str) -> None:
    if not np.isfinite(np.asarray(X, dtype=float)).all():
        raise RuntimeError(f"{tag}: 特征矩阵含 NaN/inf")


def claim_quantiles(claim: np.ndarray, quantiles: Sequence[float] = C.QUANTILES) -> np.ndarray:
    """只在训练折上调用。"""
    v = np.asarray(claim, dtype=float)
    med = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
    v = np.where(np.isfinite(v), v, med)
    return np.asarray(np.nanpercentile(v, list(quantiles)), dtype=float)


def assign_tiers(claim: np.ndarray, q: np.ndarray, fallback: Optional[float] = None) -> np.ndarray:
    """用训练折阈值给任意样本分层（区间右闭，与 pd.cut 默认一致）。"""
    v = np.asarray(claim, dtype=float)
    if fallback is None:
        fallback = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
    v = np.where(np.isfinite(v), v, fallback)
    idx = np.searchsorted(np.asarray(q, dtype=float), v, side="left")
    idx = np.clip(idx, 0, len(C.TIERS) - 1)
    return np.asarray([C.TIERS[i] for i in idx])


def compute_tiers(claim_train: np.ndarray, claim_eval: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """训练折阈值 + 两侧分层标签（保证口径一致、验证折不参与阈值计算）。"""
    q = claim_quantiles(claim_train)
    med = float(np.nanmedian(np.asarray(claim_train, dtype=float)))
    return q, assign_tiers(claim_train, q, med), assign_tiers(claim_eval, q, med)


def carve_holdout(n: int, frac: float = 0.12, seed: int = C.SEED, min_rows: int = 30) -> np.ndarray:
    """从**训练折**内部切出早停验证子集，绝不使用外层验证折。"""
    if n <= 2 * min_rows:
        k = max(1, int(round(n * frac)))
    else:
        k = max(min_rows, int(round(n * frac)))
    k = min(k, n - 1) if n > 1 else 0
    if k <= 0:
        return np.array([], dtype=int)
    rng = np.random.RandomState(seed)
    return np.sort(rng.choice(n, size=k, replace=False))


def assert_disjoint(fit_idx: np.ndarray, es_idx: np.ndarray, eval_idx: np.ndarray, tag: str = "") -> None:
    """早停子集必须属于训练折，且与评估折严格不相交。"""
    fit_idx = np.asarray(fit_idx)
    es_idx = np.asarray(es_idx)
    eval_idx = np.asarray(eval_idx)
    if len(np.intersect1d(es_idx, fit_idx)) != len(es_idx):
        raise AssertionError(f"{tag}: 早停子集不在训练折内")
    if len(np.intersect1d(es_idx, eval_idx)) > 0:
        raise AssertionError(f"{tag}: 早停子集与评估折重叠（数据泄漏）")
