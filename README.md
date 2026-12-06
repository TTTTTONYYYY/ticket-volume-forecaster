# 白盒周度工单量预测模型（Prophet 基线 × 事件乘数）

> **一句话定位**：面向客服排班、备货与容量规划的白盒周度工单预测工具，将复杂的波动拆解为“自然需求基线（Baseline）× 促销事件乘数（M）”，让业务既拿得出高精度预测，又能拿计算器逐周手算复核。

---

## 一、项目简介

本项目源自我在**拓竹科技（Bambu Lab）客服与售后数据分析实习**期间独立搭建并交付业务每周自运行的周度工单量预测方案，现已**彻底脱敏并工程化重构**（借助 AI Coding 工具协助落地）为配置驱动的开源版本。

- **脱敏边界**：仓库内不含任何真实企业历史工单量、真实事件乘数、具体产品型号或内部事故名称；业务线已泛化为 `general_support` 与 `technical_support`，全部示例图表与基准数据均由内置合成数据生成器（`seed=42`）跑出。

---

## 二、业务痛点与核心功能

### 解决的 4 个一线排班痛点
1. **成长趋势与大促脉冲混杂**：传统“去年同期 × 经验系数”既跟不上自然增长，又容易把去年某次突发事件当成今年常态，人工平均误差 ~20%（大促期超 25%）；
2. **短历史 + 强噪声数据困境**：可用周度数据仅约一年半，且夹杂大促波峰与一次性物流/系统异常，直接上复杂黑盒模型极易过拟合；
3. **业务方不信任黑盒数字**：排班主管需要对预测结果追因并向上汇报，解释不清“为什么下周多出 800 单”的方案无法落地；
4. **交付与运维门槛高**：运营同学不写代码，模型若依赖分析师每周手动跑脚本，交接后极易中断退回拍脑袋模式。

### 核心功能亮点
- **白盒公式可手算复核**：全流程严格遵循 $\text{Weekly Forecast}_t = \text{Baseline}_t \times M_t$，输出看板逐周拆解基线、生效事件与乘数。
- **历史周智能三分类**：将历史周分为**干净周**（拟合基线）、**事件周**（学习乘数 $M$）与**异常周**（彻底隔离），防止一次性召回/系统故障污染参数。
- **三级优先级“人机协同”**：未来事件乘数 $M$ 支持 **业务手填 > 历史近期加权推荐 > 兜底 `1.0`**，全新未见活动自动退化为纯基线预测。
- **排班友好交付物**：一键输出 **8-Sheet Excel 看板 + 3 张诊断图表**，并附带基于基线置信区间与历史 `[min_M, max_M]` 的 **Staffing Range（保守–峰值排班区间）**。

---

## 三、核心设计与技术亮点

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

1. **为什么不用 Prophet 内置 `holidays` 或黑盒 ML（XGBoost / LSTM）**：内置节假日系数封装在 Stan 后端、运营无法手改；黑盒模型在 ~80~130 条短周度样本上易过拟合。外挂乘数 $M$ 既能随业务规模自适应缩放，又允许人工随时覆盖。
2. **双业务线配置化（`config/profiles.yaml`）**：消除原交接版双目录重复代码，将 `general_support`（`multiplicative` 季节性、`m_decay=0.50`）与 `technical_support`（`additive` 季节性、`m_decay=0.30`）收口进统一配置，多事件重叠支持 `capped_multiply` 上限熔断。
3. **短序列防过拟合控制**：关闭周内季节性、将年季节性傅里叶阶数压低至 `3`，并对少于 78 周干净样本或单次历史事件自动标出低置信告警。
4. **防泄漏三方基准对比与多维指标**：新增严格时间截断的 `benchmark_models()`（对比 `Seasonal Naive`、`Pure Prophet` 与 `Baseline × M`），用 **`MAPE + WAPE + MAE + Bias`** 避免单一 MAPE 在低基数下失真或掩盖严重低估方向。

| 业务线 | 对比模型（4 Folds 含事件周基准） | MAPE (%) | WAPE (%) | MAE | Bias (%) |
|---|---|---|---|---|---|
| `general_support` | Seasonal Naive (YoY 52w) | 11.75 | 12.33 | 1514.25 | -12.33 |
| `general_support` | Pure Prophet (Unsplit) | 8.53 | 8.91 | 1094.30 | -8.91 |
| `general_support` | **White-Box Baseline × M** | **7.10** | **7.52** | **923.73** | **-1.87** |
| `technical_support` | Seasonal Naive (YoY 52w) | 21.46 | 21.06 | 1370.25 | -21.06 |
| `technical_support` | Pure Prophet (Unsplit) | 2.91 | 2.68 | 174.41 | -2.13 |
| `technical_support` | **White-Box Baseline × M** | **2.66** | **2.42** | **157.58** | **-2.14** |

---

## 四、能力边界与演进方向（Roadmap）

- **能力边界**：模型假设自然需求在未来 4～12 周延续线性趋势，且史上从未出现过的全新商业活动仍需人工填写乘数 $M$（未填兜底 `1.0`）；若渠道下线或业务结构发生突变，需重新标定训练起点。
- **演进方向**：① 引入发货量、活跃设备激活数等**上游领先指标**作为外生回归变量，缩短新品周期冷启动滞后；② 结合各业务线单均处理时长（AHT）与工时利用率，直接将预测单量换算为周度所需客服 **FTE 人力建议**。

---

## 五、快速开始与自检验证

| 历史拟合与未来预测总览（`general_support`） | 未来逐周拆解：`Baseline + Event Uplift` |
|---|---|
| ![Overview](assets/chart_overview.png) | ![Future Decomposition](assets/chart_future_forecast.png) |

| 滚动回测与三方基准对比（含事件周，防泄漏） | 趋势驱动型业务线总览（`technical_support`） |
|---|---|
| ![Backtest and Benchmark](assets/chart_backtest.png) | ![Technical Overview](assets/chart_technical_overview.png) |

```bash
# 1. 环境准备（建议 Python 3.10+）与安装依赖
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. 一键运行合成数据 Demo（自动生成台账、训练回测并输出 8-Sheet 看板至 output/）
python3 -m forecaster demo

# 3. 生成空白模板或使用自定义 Excel 运行预测
python3 -m forecaster generate-template --profile general_support --output data/my_input.xlsx
python3 -m forecaster run --profile general_support --input data/my_input.xlsx

# 4. 运行自动化单元测试与 Prophet 集成测试
pytest -v
```

> **合成数据实测参考（`seed=42`，130 周序列）**：干净周 6 Folds 滚动回测 `general_support` 平均 `MAPE = 1.66%`、`technical_support` 平均 `MAPE = 0.74%`；`pytest -v` 校验口径优先级、重叠熔断与白盒恒等式全绿通过。

---

## 六、目录结构与延伸阅读

| 目录 / 文件 | 核心职责 |
|---|---|
| [config/profiles.yaml](config/profiles.yaml) | 业务线配置文件（`general_support` / `technical_support` 默认超参、重叠熔断上限等） |
| `forecaster/` | 核心包：输入校验（`data_loader.py`）、基线与基准对比（`baseline.py`）、事件乘数（`events.py`）、主流程（`forecaster.py`）、看板归档（`reporter.py`）与合成 Demo（`mock_data.py`） |
| `tests/` | `test_forecaster.py` 单元测试与端到端 Prophet 集成测试 |
| `scripts/` | macOS / Windows 一键运行脚本（`run_demo.sh` / `run_demo.bat`） |

更详细的业务背景、建模取舍与工程演进说明，请参阅：[项目说明文档.md](项目说明文档.md)。
