"""Comprehensive unit and integration tests for the white-box forecaster."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

from forecaster.baseline import clean_weeks
from forecaster.config import ForecastSettings, ProfileConfig, load_profiles
from forecaster.data_loader import load_inputs
from forecaster.events import (
    build_occurrences,
    build_recommended_M,
    combine_week_multipliers,
    resolve_event_M,
)
from forecaster.forecaster import run_forecast
from forecaster.mock_data import generate_demo_workbook
from forecaster.reporter import export_report
from forecaster.template_generator import write_input_workbook


def _make_profile(tmp_path: Path) -> ProfileConfig:
    return ProfileConfig(
        name="test_profile",
        description="Test profile",
        default_input=tmp_path / "in.xlsx",
        output_root=tmp_path / "out",
        settings=ForecastSettings(
            forecast_start="2025-07-07",
            horizons=[4, 8],
            m_decay=0.5,
            min_clean_weeks=20,
            overlap_strategy="capped_multiply",
            max_multiplier=2.2,
        ),
    )


def _mock_fitter(clean_df: pd.DataFrame, settings: ForecastSettings) -> float:
    return float(clean_df["volume"].mean())


def _mock_predictor(model_mean: float, dates) -> pd.DataFrame:
    ds_list = pd.to_datetime(list(dates))
    return pd.DataFrame(
        {
            "ds": ds_list,
            "baseline": np.full(len(ds_list), model_mean, dtype=float),
            "baseline_lower": np.full(len(ds_list), model_mean * 0.9, dtype=float),
            "baseline_upper": np.full(len(ds_list), model_mean * 1.1, dtype=float),
        }
    )


def test_config_validation_rejects_invalid_params(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        """
profiles:
  broken:
    seasonality_mode: "exponential"
    m_decay: 0.5
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="seasonality_mode"):
        load_profiles(bad_yaml)

    s = ForecastSettings(m_decay=1.5)
    with pytest.raises(ValueError, match="m_decay"):
        s.validate()

    s2 = ForecastSettings(overlap_strategy="invalid")
    with pytest.raises(ValueError, match="overlap_strategy"):
        s2.validate()


def test_data_loader_warnings_and_chinese_aliases(tmp_path: Path) -> None:
    profile = _make_profile(tmp_path)
    wb_path = tmp_path / "dirty_cn.xlsx"

    # Build a Chinese-header workbook containing deliberate anomalies & validation issues
    dates = pd.date_range("2025-01-06", periods=24, freq="W-MON")
    hist_rows = []
    for i, dt in enumerate(dates):
        if i == 3:
            # Non-Monday date
            d_str = (dt + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
        elif i == 8:
            # Missing volume -> skipped + causes 14-day gap
            hist_rows.append(
                {
                    "周起始日期": dt.strftime("%Y-%m-%d"),
                    "工单量": None,
                    "事件": "",
                    "是否异常": "",
                }
            )
            continue
        else:
            d_str = dt.strftime("%Y-%m-%d")

        hist_rows.append(
            {
                "周起始日期": d_str,
                "工单量": 1000 + i * 10,
                "事件": "2025：黑五" if i == 10 else "",
                "是否异常": "是" if i == 10 else "",
            }
        )

    history_df = pd.DataFrame(hist_rows)
    future_df = pd.DataFrame(
        [
            {
                "事件名称": "错序事件",
                "事件类型": "黑五",
                "开始周一": "2025-08-18",
                "结束周一": "2025-08-11",
                "手填M": None,
            }
        ]
    )
    settings_df = pd.DataFrame([{"parameter": "预测起始周一", "value": "2025-07-07"}])
    rules_df = pd.DataFrame([{"关键词": "黑五", "事件类型": "黑五"}])

    with pd.ExcelWriter(wb_path, engine="openpyxl") as writer:
        history_df.to_excel(writer, sheet_name="历史周度数据", index=False)
        future_df.to_excel(writer, sheet_name="未来事件", index=False)
        settings_df.to_excel(writer, sheet_name="预测设置", index=False)
        rules_df.to_excel(writer, sheet_name="类型识别规则", index=False)

    inputs = load_inputs(wb_path, profile)
    cats = {w.category for w in inputs.warnings}
    assert "missing_volume" in cats
    assert "non_monday_date" in cats
    assert "non_weekly_gap" in cats
    assert "anomaly_overrides_event" in cats
    assert "inverted_future_event_dates" in cats
    assert "short_history_span" in cats
    assert inputs.future_events.empty


def test_clean_weeks_minimum_guard() -> None:
    df = pd.DataFrame(
        {
            "week_start": pd.date_range("2025-01-06", periods=15, freq="W-MON"),
            "volume": [1000.0] * 15,
            "week_category": ["clean"] * 15,
        }
    )
    with pytest.raises(ValueError, match="at least 20"):
        clean_weeks(df, min_clean_weeks=20)


def test_events_recency_decay_and_priority_resolution() -> None:
    history_df = pd.DataFrame(
        {
            "week_start": pd.to_datetime(["2024-11-25", "2025-11-24", "2026-03-16"]),
            "volume": [1600.0, 2000.0, 1500.0],
            "event_label": ["2024 BF", "2025 BF", "2026 Launch"],
            "event_type": ["Black Friday", "Black Friday", "Launch"],
            "week_category": ["event", "event", "event"],
        }
    )
    baseline_df = pd.DataFrame(
        {
            "ds": pd.to_datetime(["2024-11-25", "2025-11-24", "2026-03-16"]),
            "baseline": [1000.0, 1000.0, 1000.0],
        }
    )

    occ = build_occurrences(history_df, baseline_df)
    assert list(occ["M"]) == [1.6, 2.0, 1.5]

    rec = build_recommended_M(occ, decay=0.5)
    bf_row = rec[rec["event_type"] == "Black Friday"].iloc[0]
    # Weights: 2025 gets 0.5^0 = 1.0, 2024 gets 0.5^1 = 0.5 -> (2.0*1 + 1.6*0.5)/1.5 = 1.8667
    assert bf_row["recommended_M"] == pytest.approx(1.8667, abs=1e-4)
    assert bf_row["confidence"] == "medium"

    launch_row = rec[rec["event_type"] == "Launch"].iloc[0]
    assert launch_row["confidence"] == "low_single_sample"

    future_df = pd.DataFrame(
        [
            {
                "event_name": "Manual BF",
                "event_type": "Black Friday",
                "start_date": pd.Timestamp("2026-11-23"),
                "end_date": pd.Timestamp("2026-11-30"),
                "manual_m": 1.75,
            },
            {
                "event_name": "Auto BF",
                "event_type": "Black Friday",
                "start_date": pd.Timestamp("2026-12-07"),
                "end_date": pd.Timestamp("2026-12-07"),
                "manual_m": None,
            },
            {
                "event_name": "New Event",
                "event_type": "Unseen",
                "start_date": pd.Timestamp("2026-12-14"),
                "end_date": pd.Timestamp("2026-12-14"),
                "manual_m": None,
            },
        ]
    )
    resolved, warnings = resolve_event_M(future_df, rec)
    assert list(resolved["m_source"]) == ["manual", "recommended", "fallback_1.0"]
    assert resolved.loc[0, "final_M"] == 1.75
    assert resolved.loc[1, "final_M"] == pytest.approx(1.8667, abs=1e-4)
    assert resolved.loc[2, "final_M"] == 1.0
    assert any(w.category == "unseen_event_fallback" for w in warnings)


def test_overlap_multiplier_strategies() -> None:
    df = pd.DataFrame(
        [
            {"final_M": 1.8, "m_lower": 1.6, "m_upper": 2.0},
            {"final_M": 1.5, "m_lower": 1.4, "m_upper": 1.6},
        ]
    )
    m_mul, _, _, note_mul = combine_week_multipliers(df, strategy="multiply", max_multiplier=2.5)
    assert m_mul == pytest.approx(2.7, abs=1e-4)
    assert note_mul == "overlap_multiplied"

    m_cap, _, _, note_cap = combine_week_multipliers(df, strategy="capped_multiply", max_multiplier=2.5)
    assert m_cap == 2.5
    assert note_cap == "overlap_capped_at_2.50"

    m_max, _, _, note_max = combine_week_multipliers(df, strategy="max", max_multiplier=2.5)
    assert m_max == 1.8
    assert note_max == "overlap_resolved_by_max"


def test_white_box_arithmetic_and_horizons_with_mock_fitter(tmp_path: Path) -> None:
    profile = _make_profile(tmp_path)
    dates = pd.date_range("2024-01-01", periods=30, freq="W-MON")
    history_df = pd.DataFrame(
        {
            "week_start": [d.strftime("%Y-%m-%d") for d in dates],
            "volume": [1000 if i != 15 else 1500 for i in range(30)],
            "event_label": ["" if i != 15 else "2024 Promo" for i in range(30)],
            "is_anomaly": ["" for _ in range(30)],
            "notes": ["" for _ in range(30)],
        }
    )
    future_df = pd.DataFrame(
        [
            {
                "event_name": "2025 Promo",
                "event_type": "Promo",
                "start_date": "2025-07-14",
                "end_date": "2025-07-21",
                "manual_m": None,
            }
        ]
    )
    settings_df = pd.DataFrame(
        [
            {"parameter": "forecast_start", "value": "2025-07-07"},
            {"parameter": "horizons", "value": "4,8"},
        ]
    )
    rules_df = pd.DataFrame([{"keyword": "Promo", "event_type": "Promo"}])

    wb_path = write_input_workbook(
        tmp_path / "mock_in.xlsx", history_df, future_df, settings_df, rules_df
    )
    inputs = load_inputs(wb_path, profile)
    result = run_forecast(
        inputs,
        profile,
        run_benchmark=False,
        fitter=_mock_fitter,
        predictor=_mock_predictor,
    )

    weekly = result.weekly
    assert len(weekly) == 8
    # Baseline = 1000.0, Promo learned M = 1500/1000 = 1.5
    assert weekly.loc[0, "M"] == 1.0
    assert weekly.loc[1, "M"] == 1.5
    assert weekly.loc[2, "M"] == 1.5
    assert np.allclose(weekly["forecast"], weekly["baseline"] * weekly["M"])
    assert np.allclose(weekly["event_uplift"], weekly["forecast"] - weekly["baseline"])

    h4 = result.horizons[result.horizons["horizon_weeks"] == 4].iloc[0]
    assert h4["forecast_total"] == pytest.approx(weekly.iloc[:4]["forecast"].sum(), abs=0.2)
    assert h4["baseline_total"] == pytest.approx(4000.0, abs=0.1)
    assert h4["event_uplift_total"] == pytest.approx(1000.0, abs=0.1)


def test_end_to_end_prophet_integration_and_export(tmp_path: Path) -> None:
    profiles = load_profiles()
    profile = profiles["general_support"]
    xlsx_in = generate_demo_workbook(profile, output_path=tmp_path / "demo_gen.xlsx", seed=42)
    inputs = load_inputs(xlsx_in, profile)
    result = run_forecast(inputs, profile, run_benchmark=True)

    assert len(result.weekly) == 12
    assert len(result.horizons) == 3
    assert not result.baseline_backtest.empty
    assert not result.benchmark.empty

    # Verify White-Box Baseline × M beats both Naive and Unsplit Prophet on synthetic benchmark
    bench = result.benchmark.set_index("model")
    wb_wape = bench.loc["White-Box Baseline × M", "wape"]
    naive_wape = bench.loc["Seasonal Naive (YoY 52w)", "wape"]
    unsplit_wape = bench.loc["Pure Prophet (Unsplit)", "wape"]
    assert wb_wape < naive_wape
    assert wb_wape < unsplit_wape

    run_dir = export_report(result, run_dir=tmp_path / "export_run")
    report_xlsx = run_dir / "weekly_forecast_report.xlsx"
    assert report_xlsx.exists()

    wb = openpyxl.load_workbook(report_xlsx)
    assert wb.sheetnames == [
        "0_Dashboard",
        "1_Weekly_Forecast",
        "2_Horizon_Summary",
        "3_Recommended_M",
        "4_Historical_Events",
        "5_Future_Events",
        "6_Backtest_Benchmark",
        "7_Validation_Warnings",
    ]
    for img_name in ("chart_overview.png", "chart_future_forecast.png", "chart_backtest.png"):
        img_path = run_dir / img_name
        assert img_path.exists()
        assert img_path.stat().st_size > 10_000
