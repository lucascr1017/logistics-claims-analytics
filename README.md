# 物流理赔风险识别与赔付预测

[简体中文](README.md) | [English](README.en.md)

面向快递物流理赔场景：输入一单理赔案件（索赔金额、保价金额、线路、网点统计、时效等），
输出 **(a) 实际赔付金额预测** 与 **(b) 理赔风险等级**（合理诉求 / 诉求偏高 / 严重超额），
并在最终输出上执行“合理≥85%、严重≤3%”的业务比例约束。

> **项目来源**：2025 年第六届 MathorCup 数学应用挑战赛——大数据竞赛（赛道 B：物流理赔风险识别及服务升级问题）参赛作品（物流理赔方向）。核心建模与编程由本人
> 独立完成。**竞赛原始数据不随仓库分发**。

## 业务背景

理赔处理需要在案件早期估算赔付金额（用于预算计提、加快结案），同时识别“赔付与索赔差距过大”
的可疑案件。两个任务共享一套特征管线，但标签定义与评估方式不同；业务上还要求任一批次中
“合理诉求”占比不低于 85%、“严重超额”不高于 3%。

## 技术栈

- Python 3.10+（在 3.12 上验证）
- pandas / NumPy、scikit-learn
- XGBoost / LightGBM / CatBoost（Stacking 基模型）
- imbalanced-learn（SMOTEENN）、SciPy
- pytest

## 模型架构

```
原始理赔表 ──► 折内特征构造 ──► 模型 ──► 业务后处理 ──► 输出
                │
                ├─ 47 列显式安全白名单（目标派生列全部剔除）
                ├─ 8 个类别键的平滑目标编码（折内 OOF，不触碰验证折标签）
                └─ 24 列线路聚合（仅在训练折内拟合）
```

**回归（赔付金额）** — `stacking_regression.py`

- 外层 5 折 **GroupKFold（按城市对分组）**；内层 3 折 OOF 训练 XGB/LGB/CatBoost；
- Ridge 元模型只在**内层 OOF**上训练；早停永远使用训练折内部切出的验证子集；
- 预测裁剪到 `[0, 索赔金额]`；
- 可选的按索赔金额四分位分层建模（阈值只在训练折上拟合）。

**分类（风险等级）** — `classification.py`

- 按索赔金额四分位分层；层内 XGBoost + **折内 SMOTEENN**（限幅采样）；
- 小样本层/单类层显式回退（全局模型或常量概率，绝不静默填 0）；
- 业务后处理：合理 ≥85%、严重 ≤3%，作用在折外预测上；
- 基于折外概率输出信息熵置信度分层。

**数据契约** — `data_io.py`：训练前逐行校验 Δ(实际赔付−索赔金额)、安全白名单、
目标派生列缺失，任一不通过直接报错。

## 目录结构

```
logistics-claims-analytics/
├── src/claims_pipeline/
│   ├── config.py                 # 可移植数据根目录 + 特征白名单/常量
│   ├── data_io.py                # 双表头读取、对齐与白名单守卫
│   ├── features.py               # 折内目标编码 + 线路聚合
│   ├── stacking_regression.py    # 诚实 Stacking、早停、业务裁剪
│   ├── classification.py         # 分层 XGB + 折内 SMOTEENN + 比例约束
│   └── official_experiment.py    # 全量消融入口（需私有数据）
├── scripts/
│   ├── run_sample.py             # 合成样例端到端演示
│   └── generate_sample_data.py   # 固定种子重新生成合成样例
├── tests/                        # 31 项 pytest（样例数据）
├── data/
│   ├── DATA_DICTIONARY.md        # 字段字典、列角色、对齐规则
│   ├── schema/                   # 两张表的表头 schema
│   └── sample/                   # 合成样例数据（非竞赛数据）
├── docs/
│   ├── OFFICIAL_EXPERIMENT.md    # 正式消融报告（私有数据指标）
│   └── RESULTS_SUMMARY.md        # 指标摘要
├── outputs/sample/               # 已提交的样例运行结果（JSON）
├── README.md  README.en.md
├── requirements.txt  .gitignore
```

## 运行方法

```bash
python -m venv .venv && .venv/Scripts/activate     # Windows
pip install -r requirements.txt
pip install -e .            # 可编辑安装，使 claims_pipeline 可直接导入
# 离线环境可用：pip install -e . --no-deps --no-build-isolation

# 1) 测试（合成样例，无需私有数据）
python -m pytest tests -q -p no:cacheprovider

# 2) 样例端到端（约 10 秒，写出 outputs/sample/sample_results.json）
python scripts/run_sample.py

# 3) 正式实验（需要私有竞赛数据）
#    目录结构：$CLAIMS_DATA_ROOT/{feature_engineered/{train,test}.csv, labels/q1_labels.xlsx}
set CLAIMS_DATA_ROOT=D:\path\to\private\data
python -m claims_pipeline.official_experiment --stage all
```

`config.py` 从 `CLAIMS_DATA_ROOT` 或内置合成样例解析全部路径，**没有硬编码绝对路径**。

## 核心结果

### A. 正式竞赛数据（私有，11167 训练 / 2792 推理）

| 任务   | 模型                | 指标                                           |
| ---- | ----------------- | -------------------------------------------- |
| 赔付回归 | XGBoost           | R² 0.7512，MAE 97.74                          |
| 赔付回归 | LightGBM          | R² 0.7485，MAE 97.91                          |
| 赔付回归 | CatBoost          | R² 0.7582，MAE 97.12                          |
| 赔付回归 | **Stacking（不分层）** | **R² 0.7585，MAE 96.77，RMSE 138.46**          |
| 赔付回归 | Stacking（分层）      | R² 0.7551，MAE 97.39                          |
| 风险分类 | 全量 XGB            | Acc 0.9747，Macro-F1 0.8027，严重类 F1 0.5761     |
| 风险分类 | 分层 XGB            | Acc 0.9750，Macro-F1 0.8096，严重类 F1 0.5957     |
| 风险分类 | **分层 + SMOTEENN** | **Acc 0.9739，Macro-F1 0.8132，严重类 F1 0.6162** |

2792 行推理：无 NaN、无越界，风险占比 89.68% / 7.34% / 2.97%（业务约束满足）。
完整消融与历史对比见 `docs/OFFICIAL_EXPERIMENT.md`。

### B. 合成样例（随仓库分发，**不可与正式结果比较**）

`python scripts/run_sample.py`（2 折、20 棵树、1200 行合成数据）会打印示例指标并写出
`outputs/sample/sample_results.json`。样例数据按构造比真实数据简单，其指标只用于证明管线可跑通。

## 假设与局限

- **竞赛数据私有**：没有 `CLAIMS_DATA_ROOT` 无法复现正式指标；仓库只分享聚合指标与管线设计。
- 合成样例保留字段结构与“赔付<索赔”的简化关系，不保留真实分布，**样例指标不能当作项目成果**。
- 业务比例约束作用在折外预测上；正式数据的 OOF 上该约束未触发（原始严重占比 <3%），
  只在部分推理批次触发。
- 分层口径为索赔金额四分位（训练/验证/推理一致）；若用赔付金额分层，会把目标信息带进路由规则。
- 标签文件必须与训练表逐行对齐；Δ 断言不是 100% 时管线会直接失败。

## 个人贡献

- 独立完成竞赛作品的建模与编程：特征工程、Stacking/分层模型、分类重采样与业务后处理、消融实验；
- 后续完成重构与复核（折内编码、泄漏白名单、诚实 Stacking、对齐守卫、31 项自动化测试），
  重构与复核过程有 AI 辅助。

## 许可

竞赛题目与私有数据版权归各自权利人所有；本仓库代码仅用于作品集展示。
