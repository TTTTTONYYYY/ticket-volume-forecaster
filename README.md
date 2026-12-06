# 白盒周度工单量预测模型（Prophet 基线 × 事件乘数）

> **项目溯源与脱敏说明**：本项目源自我在**拓竹科技（Bambu Lab）客服与售后数据分析实习**期间独立搭建并交付业务每周自运行的周度工单量预测方案，现已**彻底脱敏并工程化重构**为可配置、可复现的通用开源项目。仓库内不含任何真实企业数据、产品型号、内部事故或生产参数，所有示例均由内置合成数据生成器（`seed=42`）驱动。  
> 业务痛点、建模取舍与面试高频追问拆解请参阅：[项目说明文档.md](项目说明文档.md)。

---

## 1. 效果预览（合成数据 Demo 实测）

| 历史拟合与未来预测总览（`general_support`） | 未来逐周拆解：`Baseline + Event Uplift` |
|---|---|
| ![Overview](assets/chart_overview.png) | ![Future Decomposition](assets/chart_future_forecast.png) |

| 滚动回测与三方基准对比（含事件周，防泄漏） | 趋势驱动型业务线总览（`technical_support`） |
|---|---|
| ![Backtest and Benchmark](assets/chart_backtest.png) | ![Technical Overview](assets/chart_technical_overview.png) |

---

## 2. 整体白盒架构

核心公式始终保持对业务完全透明、可用计算器手算复核：

$$\text{Weekly Forecast}_t = \text{Baseline}_t \times M_t$$

```mermaid
flowchart LR
    A["1. Excel 输入与校验<br/>(data_loader.py)"] -->|"history / future_events<br/>settings / type_rules"| B{"2. 历史周三分类"}
    B -->|"干净周 (无事件且非异常)"| C["3. Prophet 基线拟合<br/>(baseline.py)<br/>linear + yearly(order=3)"]
    B -->|"事件周 (有事件且非异常)"| D["4. 历史事件 M 学习<br/>(events.py)<br/>M = actual_sum / baseline_sum"]
    B -->|"异常周 (人工标注)"| X["彻底剔除，防止污染"]
    C --> D
    D -->|"按年份近期衰减加权<br/>w = decay^(max_year - year)"| E["5. 未来 M 三级优先级解析<br/>手填 > 历史推荐 > 兜底 1.0"]
    C --> F["6. 未来逐周预测与档位汇总<br/>(forecaster.py)<br/>输出 4w/8w/12w + 排班置信区间"]
    E --> F
    F --> G["7. 归档交付物 (reporter.py)<br/>8-Sheet Excel 看板 + 3 张 PNG 图表"]
```

---

## 3. 关键设计取舍（为什么不是黑盒 ML？）

| 方案对比 | 核心机制 | 优点 | 业务排班场景下的局限 / 结论 |
|---|---|---|---|
| **传统人工经验（YoY）** | 去年同期 × 人工拍脑袋系数 | 简单直观 | 忽略持续增长趋势与系统性偏差，在合成基准测试中出现 `-12.33% ~ -21.06%` 低估偏差 |
| **Pure Prophet（未拆分事件）** | 全部非异常周直接喂给 Prophet | 实现简单 | 会把历史大促尖峰当成长期趋势或季节性波峰，导致非大促期虚高、大促期欠拟合 |
| **Prophet 内置 Holidays** | 将事件作为加法/乘法回归项由 Stan 联合估计 | 自动拟合 | 系数封装在内部，运营看不懂也无法在 Excel 中手改，且短历史下易与年周期耦合 |
| **XGBoost / LSTM 等黑盒** | 滞后特征 + 树模型 / 序列模型 | 非线性表达强 | 仅 ~1.5~2.5 年周度样本（~80~130 条）极易过拟合，且业务方不敢用于真金白银排班 |
| **本方案（Baseline × M）** | **干净周拟合自然基线 + 事件乘数显式解耦** | **业务可手算复核、支持人工覆盖与单次异常隔离、无历史事件自动退化为基线** | **兼顾精度与可控性，已在交付实践中验证业务采纳度** |

---

## 4. 工程化重构对比（对比原实习交接版本）

| 优化维度 | 原业务交接版本 | 重构后开源工程版本 |
|---|---|---|
| **代码组织** | `GENERAL` 与 `TECH` 各复制一套完整 `src/` 与 `run.py` | 合并为统一 `forecaster/` 核心包，通过 [config/profiles.yaml](config/profiles.yaml) 配置驱动两条业务线 |
| **模型验证** | 仅对干净周做单模型滚动回测 MAPE | 新增防泄漏三方基准对比（`Seasonal Naive` vs `Pure Prophet` vs `Baseline × M`），补全 `WAPE`、`MAE`、`Bias` |
| **排班决策支持** | 仅输出点预测值，多事件重叠直接相乘 | 引入基线置信区间与历史 `[min_M, max_M]` 传导的 **Staffing Range**；多事件重叠支持 `capped_multiply` 上限熔断 |
| **可复现与跨平台** | 依赖本地真实 Excel 与 Windows `.bat` | 内置确定性合成数据生成器 `demo` 子命令；纯英文图表标签避免 macOS/Linux 中文方块乱码；兼容中英文表头 |
| **质量保障** | 依赖人工运行检查 | 配备 `pytest` 单元测试与端到端 Prophet 集成测试，验证口径优先级、重叠策略与白盒恒等式 |

---

## 5. 合成数据实测指标（`python -m forecaster demo`）

以下结果全部来自本仓库内置合成数据生成器（`seed=42`，130 周模拟序列，**非真实企业数据**）：

### 5.1 干净周滚动回测（6 Folds，4 周累计口径）
- `general_support`：平均 `MAPE = 1.66%`
- `technical_support`：平均 `MAPE = 0.74%`

### 5.2 防泄漏三方端到端基准对比（4 Folds，含事件周）

| 业务线 | 对比模型 | MAPE (%) | WAPE (%) | MAE | Bias (%) |
|---|---|---|---|---|---|
| `general_support` | Seasonal Naive (YoY 52w) | 11.75 | 12.33 | 1514.25 | -12.33 |
| `general_support` | Pure Prophet (Unsplit) | 8.53 | 8.91 | 1094.30 | -8.91 |
| `general_support` | **White-Box Baseline × M** | **7.10** | **7.52** | **923.73** | **-1.87** |
| `technical_support` | Seasonal Naive (YoY 52w) | 21.46 | 21.06 | 1370.25 | -21.06 |
| `technical_support` | Pure Prophet (Unsplit) | 2.91 | 2.68 | 174.41 | -2.13 |
| `technical_support` | **White-Box Baseline × M** | **2.66** | **2.42** | **157.58** | **-2.14** |

---

## 6. 目录结构

| 路径 | 职责说明 |
|---|---|
| [config/profiles.yaml](config/profiles.yaml) | 业务线配置文件（`general_support` / `technical_support` 默认超参、重叠乘数上限等） |
| [forecaster/config.py](forecaster/config.py) | 配置数据类与参数合法性校验 |
| [forecaster/data_loader.py](forecaster/data_loader.py) | 4-Sheet Excel 解析（兼容中英文列名）、事件类型关键词匹配与非阻塞校验告警 |
| [forecaster/baseline.py](forecaster/baseline.py) | 干净周筛选、Prophet 基线训练、干净周滚动回测与三方防泄漏对比 |
| [forecaster/events.py](forecaster/events.py) | 历史事件 `M` 聚合、年份近期衰减加权、三级优先级解析与多事件叠加控制 |
| [forecaster/forecaster.py](forecaster/forecaster.py) | 五步白盒预测主流程、白盒恒等式校验、排班置信区间与多档位累加 |
| [forecaster/reporter.py](forecaster/reporter.py) | 3 张诊断图表绘制与 8-Sheet 格式化 Excel 看板归档 |
| [forecaster/mock_data.py](forecaster/mock_data.py) | 确定性合成数据生成器（含可控趋势、周期、大促事件与模拟异常周） |
| [forecaster/template_generator.py](forecaster/template_generator.py) | 空白 4-Sheet 输入模板生成器 |
| [forecaster/__main__.py](forecaster/__main__.py) | CLI 入口（`demo` / `run` / `generate-template` / `profiles`） |
| [tests/test_forecaster.py](tests/test_forecaster.py) | 覆盖配置校验、数据告警、乘数逻辑、白盒恒等式与 Prophet 集成的测试套件 |
| [项目说明文档.md](项目说明文档.md) | 面向业务方与面试官的详细业务背景、设计思路与高频追问拆解 |

---

## 7. 快速开始

### 7.1 环境准备（建议 Python 3.10+）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> 注：`prophet` 依赖 `cmdstanpy`，首次安装耗时相对较长。

### 7.2 一键运行完整合成数据 Demo

无需准备任何外部文件，自动生成两套业务线合成台账、完成训练回测并输出 8-Sheet Excel 看板至 `output/<profile>/runs/<timestamp>/`：

```bash
python3 -m forecaster demo
```

Windows / macOS 一键脚本见 [scripts/run_demo.bat](scripts/run_demo.bat) 与 [scripts/run_demo.sh](scripts/run_demo.sh)。

### 7.3 使用自定义 Excel 运行或生成空白模板

```bash
# 查看已配置的业务线 Profile
python3 -m forecaster profiles

# 生成空白 4-Sheet 输入模板
python3 -m forecaster generate-template --profile general_support --output data/my_input.xlsx

# 基于自定义输入运行预测
python3 -m forecaster run --profile general_support --input data/my_input.xlsx
```

### 7.4 运行自动化测试

```bash
pytest -v
```
