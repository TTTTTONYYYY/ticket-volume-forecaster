"""Deterministic synthetic data generator for desensitized end-to-end demos."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from forecaster.config import ProfileConfig
from forecaster.template_generator import write_input_workbook


def _build_general_support_dataset(seed: int = 42) -> Dict[str, pd.DataFrame]:
    """Generate 130 weeks (2024-01-01 to 2026-06-22) of synthetic general support tickets."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", "2026-06-22", freq="W-MON")

    # Recurring synthetic events and one-off anomalies (strictly fictional values).
    event_windows = [
        ("2024-06-17", "2024-06-24", "2024 Mid-Year Promo", 1.38),
        ("2024-11-25", "2024-12-02", "2024 Black Friday", 1.72),
        ("2024-12-23", "2024-12-30", "2024 Holiday Sale", 1.46),
        ("2025-06-16", "2025-06-23", "2025 Mid-Year Promo", 1.34),
        ("2025-11-24", "2025-12-01", "2025 Black Friday", 1.66),
        ("2025-12-22", "2025-12-29", "2025 Holiday Sale", 1.42),
        ("2026-03-16", "2026-03-23", "2026 Spring Product Launch", 1.50),
        ("2026-06-08", "2026-06-15", "2026 Mid-Year Promo", 1.31),
    ]
    anomaly_weeks = {
        pd.Timestamp("2024-09-09"): (1.58, "Simulated logistics disruption"),
        pd.Timestamp("2025-08-18"): (1.52, "Simulated payment gateway outage"),
    }

    rows = []
    for i, dt in enumerate(dates):
        day_of_year = dt.dayofyear
        # Moderate upward trend + multiplicative annual wave + Gaussian noise
        base = 2000.0 + 4.8 * i
        seasonal = 1.0 + 0.12 * np.sin(2 * np.pi * (day_of_year - 30) / 365.25)
        noise = rng.normal(1.0, 0.03)
        clean_vol = base * seasonal * noise

        ev_label = ""
        is_anom = ""
        notes = ""
        mult = 1.0

        for s_str, e_str, label, true_m in event_windows:
            if pd.Timestamp(s_str) <= dt <= pd.Timestamp(e_str):
                ev_label = label
                mult = true_m * rng.normal(1.0, 0.015)
                break

        if dt in anomaly_weeks:
            anom_m, anom_note = anomaly_weeks[dt]
            is_anom = "Yes"
            notes = anom_note
            mult = anom_m

        rows.append(
            {
                "week_start": dt.strftime("%Y-%m-%d"),
                "volume": int(round(clean_vol * mult)),
                "event_label": ev_label,
                "is_anomaly": is_anom,
                "notes": notes,
            }
        )

    history_df = pd.DataFrame(rows)

    # Future events inside the 12-week forecast window (starting 2026-06-29) testing all 3 M tiers:
    # 1) recommended (Mid-Year Promo, 3 historical samples)
    # 2) manual override (Autumn Product Launch)
    # 3) unseen fallback 1.0 (Brand New Loyalty Day)
    future_events_df = pd.DataFrame(
        [
            {
                "event_name": "2026 Summer Encore Sale",
                "event_type": "Mid-Year Promo",
                "start_date": "2026-07-13",
                "end_date": "2026-07-20",
                "manual_m": None,
            },
            {
                "event_name": "2026 Autumn Product Launch",
                "event_type": "Product Launch",
                "start_date": "2026-08-17",
                "end_date": "2026-08-24",
                "manual_m": 1.45,
            },
            {
                "event_name": "2026 Brand New Loyalty Day",
                "event_type": "Loyalty Day",
                "start_date": "2026-09-07",
                "end_date": "2026-09-07",
                "manual_m": None,
            },
        ]
    )

    type_rules_df = pd.DataFrame(
        [
            {"keyword": "Black Friday", "event_type": "Black Friday"},
            {"keyword": "Holiday Sale", "event_type": "Holiday Sale"},
            {"keyword": "Mid-Year Promo", "event_type": "Mid-Year Promo"},
            {"keyword": "Product Launch", "event_type": "Product Launch"},
        ]
    )

    settings_df = pd.DataFrame(
        [
            {"parameter": "forecast_start", "value": "2026-06-29"},
            {"parameter": "horizons", "value": "4,8,12"},
            {"parameter": "yearly_fourier_order", "value": 3},
            {"parameter": "changepoint_prior_scale", "value": 0.10},
            {"parameter": "seasonality_mode", "value": "multiplicative"},
            {"parameter": "m_decay", "value": 0.50},
        ]
    )

    return {
        "history": history_df,
        "future_events": future_events_df,
        "settings": settings_df,
        "type_rules": type_rules_df,
    }


def _build_technical_support_dataset(seed: int = 42) -> Dict[str, pd.DataFrame]:
    """Generate 130 weeks of synthetic technical support tickets (trend-driven, additive)."""
    rng = np.random.default_rng(seed + 100)
    dates = pd.date_range("2024-01-01", "2026-06-22", freq="W-MON")

    event_windows = [
        ("2025-04-14", "2025-04-21", "2025 Firmware Release", 1.18),
    ]
    anomaly_weeks = {
        pd.Timestamp("2025-10-13"): (1.48, "Simulated cloud telemetry outage"),
    }

    rows = []
    for i, dt in enumerate(dates):
        day_of_year = dt.dayofyear
        base = 800.0 + 6.8 * i
        additive_seasonal = 65.0 * np.sin(2 * np.pi * (day_of_year - 15) / 365.25)
        noise = rng.normal(0.0, 22.0)
        clean_vol = max(100.0, base + additive_seasonal + noise)

        ev_label = ""
        is_anom = ""
        notes = ""
        mult = 1.0

        for s_str, e_str, label, true_m in event_windows:
            if pd.Timestamp(s_str) <= dt <= pd.Timestamp(e_str):
                ev_label = label
                mult = true_m
                break

        if dt in anomaly_weeks:
            anom_m, anom_note = anomaly_weeks[dt]
            is_anom = "Yes"
            notes = anom_note
            mult = anom_m

        rows.append(
            {
                "week_start": dt.strftime("%Y-%m-%d"),
                "volume": int(round(clean_vol * mult)),
                "event_label": ev_label,
                "is_anomaly": is_anom,
                "notes": notes,
            }
        )

    history_df = pd.DataFrame(rows)
    future_events_df = pd.DataFrame(
        columns=["event_name", "event_type", "start_date", "end_date", "manual_m"]
    )
    type_rules_df = pd.DataFrame(
        [{"keyword": "Firmware", "event_type": "Firmware Release"}]
    )
    settings_df = pd.DataFrame(
        [
            {"parameter": "forecast_start", "value": "2026-06-29"},
            {"parameter": "horizons", "value": "4,8,12"},
            {"parameter": "yearly_fourier_order", "value": 3},
            {"parameter": "changepoint_prior_scale", "value": 0.12},
            {"parameter": "seasonality_mode", "value": "additive"},
            {"parameter": "m_decay", "value": 0.30},
        ]
    )

    return {
        "history": history_df,
        "future_events": future_events_df,
        "settings": settings_df,
        "type_rules": type_rules_df,
    }


def generate_demo_workbook(
    profile: ProfileConfig, output_path: str | Path | None = None, seed: int = 42
) -> Path:
    """Create a synthetic demo Excel workbook for the given profile."""
    if profile.name == "technical_support":
        sheets = _build_technical_support_dataset(seed=seed)
    else:
        sheets = _build_general_support_dataset(seed=seed)

    target = Path(output_path) if output_path is not None else profile.default_input
    return write_input_workbook(
        target,
        history_df=sheets["history"],
        future_events_df=sheets["future_events"],
        settings_df=sheets["settings"],
        type_rules_df=sheets["type_rules"],
    )
