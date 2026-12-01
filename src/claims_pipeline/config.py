# -*- coding: utf-8 -*-
"""Global configuration: portable data roots, feature whitelist, business constants.

Path resolution (no absolute paths are hard-coded):

* ``CLAIMS_DATA_ROOT`` environment variable -> official/private data root
  (expected layout: ``feature_engineered/train.csv``, ``feature_engineered/test.csv``,
  ``labels/q1_labels.xlsx``).
* otherwise the bundled **synthetic sample** at ``data/sample`` is used.

Helper functions ``use_sample()`` / ``use_official()`` switch the active root at runtime.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_MODE = os.environ.get("CLAIMS_DATA_MODE", "sample").strip().lower()


def _bind(root: Path) -> None:
    global DATA_ROOT, FE_TRAIN, FE_TEST, Q1_XLSX, RAW_TRAIN, RAW_TEST
    DATA_ROOT = Path(root)
    FE_TRAIN = DATA_ROOT / "feature_engineered" / "train.csv"
    FE_TEST = DATA_ROOT / "feature_engineered" / "test.csv"
    Q1_XLSX = DATA_ROOT / "labels" / "q1_labels.xlsx"
    RAW_TRAIN = DATA_ROOT / "raw" / "train.csv"
    RAW_TEST = DATA_ROOT / "raw" / "test.csv"


def use_sample() -> None:
    """Point the pipeline to the bundled synthetic sample data."""
    global OUT_DIR
    _bind(REPO_ROOT / "data" / "sample")
    OUT_DIR = REPO_ROOT / "outputs" / "sample"


def use_official(root: str | os.PathLike | None = None) -> None:
    """Point the pipeline to private/official data (not shipped with this repo)."""
    global OUT_DIR
    env_root = os.environ.get("CLAIMS_DATA_ROOT")
    candidate = root or env_root
    if not candidate:
        raise RuntimeError("Set CLAIMS_DATA_ROOT or pass a root to use_official().")
    _bind(Path(candidate))
    OUT_DIR = REPO_ROOT / "outputs" / "official"


DATA_ROOT = REPO_ROOT / "data" / "sample"
OUT_DIR = REPO_ROOT / "outputs" / "sample"
_bind(DATA_ROOT)
if DATA_MODE == "official" and os.environ.get("CLAIMS_DATA_ROOT"):
    use_official()

SEED = 42
N_JOBS = 4

# ---------------- 核心列 ----------------
TARGET = "实际赔付金额|payment_real_money"
CLAIM = "索赔金额|payment_contract_money"
CITY_PAIR = "城市对|city_pair"

# ---------------- 必须排除的列（结构性泄漏） ----------------
# 6 个目标派生列 + 金额层级（由真实赔付四分位生成）
TARGET_DERIVED = (
    "实际赔付金额|payment_real_money",
    "索赔差额D|claim_gap",
    "相对索赔差额R|relative_overclaim_R",
    "实际金额_log|actual_log",
    "索赔-实际差额|claim_minus_actual",
    "相对差额_对实际|rel_gap_over_actual",
    "金额层级|amount_tier",
)

# 原特征工程中“单次全局 OOF”算好的 8 个目标编码列 —— 本轮全部作废、按折重算
GLOBAL_TE_COLS = (
    "商品类型_te|goods_category_te",
    "异常原因_te|abnormal_reason_te",
    "线路类型_te|route_type_te",
    "进线渠道_te|source_te",
    "寄件B/C_te|bc_source_te",
    "始发城市_te|start_city_id_te",
    "目的城市_te|end_city_id_te",
    "城市对_te|city_pair_te",
)

# 原 feature_route_agg 线路聚合列（按折重算）
ROUTE_AGG_MARKERS = ("_均值_", "_方差_", "_mean_", "_std_")

# 标识符（无业务含义、且可能承载采集顺序），不作为特征
ID_COLS = ("寄件人id|consigner_id", "收件人id|receiver_id")

# ---------------- 显式安全列白名单（47 列） ----------------
SAFE_NUMERIC = (
    "线路类型|route_type",
    "是否c2c|is_customer_to_customer",
    "是否生鲜妥投及时|is_fresh_and_delv_promise",
    "保价金额|waybill_price_protect_money",
    "始发城市|start_city_id",
    "目的城市|end_city_id",
    "寄件是否内部|is_staff",
    "配送超时时长|plan_delv_to_real_delv_diff",
    "妥投到进线时长|real_delv_to_case_create_diff",
    "索赔金额|payment_contract_money",
    "新旧程度|goods_level",
    "始发网点发单量|start_node_waybill_num",
    "始发网点万单理赔率|start_node_accident_rate",
    "始发网点赔付比例|start_node_real_claim_num_ratio",
    "目的网点发单量|end_node_waybill_num",
    "目的网点万单理赔率|end_node_accident_rate",
    "目的网点赔付比例|end_node_real_claim_num_ratio",
    "是否延迟|is_delayed",
    "延迟时长|delayed_hours",
    "保价金额_log|insured_log",
    "索赔金额_log|claim_log",
    "索赔占保价|claim_over_insured",
    "始发发单量_log|start_waybill_log",
    "目的发单量_log|end_waybill_log",
    "始发网点风险分|start_node_risk_score",
    "目的网点风险分|end_node_risk_score",
    "网点风险差异|node_risk_diff",
    "是否高价值商品|is_high_value",
    "寄件次数|consigner_degree",
    "收件次数|receiver_degree",
    "寄件唯一收件人|consigner_unique_receivers",
    "收件唯一寄件人|receiver_unique_consigners",
    "寄收对频次|pair_frequency",
    "始发城市_频次|start_city_id_freq",
    "始发城市_频率|start_city_id_rate",
    "目的城市_频次|end_city_id_freq",
    "目的城市_频率|end_city_id_rate",
    "城市对_频次|city_pair_freq",
    "城市对_频率|city_pair_rate",
    "异常原因_频次|abnormal_reason_freq",
    "异常原因_频率|abnormal_reason_rate",
    "进线渠道_频次|source_freq",
    "进线渠道_频率|source_rate",
    "线路类型_频次|route_type_freq",
    "线路类型_频率|route_type_rate",
    "商品类型_频次|goods_category_freq",
    "商品类型_频率|goods_category_rate",
)

# ---------------- 折内重算的目标编码 / 线路聚合 ----------------
TE_KEYS = (
    "商品类型|goods_category",
    "异常原因|abnormal_reason",
    "线路类型|route_type",
    "进线渠道|source",
    "寄件B/C|bc_source",
    "始发城市|start_city_id",
    "目的城市|end_city_id",
    "城市对|city_pair",
)

ROUTE_KEYS = (
    "城市对|city_pair",
    "始发城市|start_city_id",
    "目的城市|end_city_id",
)

ROUTE_VALUES = (
    "索赔金额|payment_contract_money",
    "保价金额|waybill_price_protect_money",
    "始发网点万单理赔率|start_node_accident_rate",
    "目的网点万单理赔率|end_node_accident_rate",
)

# ---------------- 分层（统一按索赔金额四分位） ----------------
TIERS = ("T1", "T2", "T3", "T4")
QUANTILES = (25, 50, 75)

# ---------------- 业务约束 ----------------
MIN_REASONABLE_RATE = 0.85
MAX_SEVERE_RATE = 0.03
CLIP_LOW = 0.0

# 分类标签
LABEL_CN = {0: "合理诉求", 1: "诉求偏高", 2: "严重超额"}


def forbidden_columns():
    """返回所有禁止进入模型的特征列（用于断言）。"""
    return set(TARGET_DERIVED) | set(GLOBAL_TE_COLS) | set(ID_COLS)


def is_route_agg_col(col: str) -> bool:
    return any(marker in col for marker in ROUTE_AGG_MARKERS)
