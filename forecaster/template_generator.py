"""Input Excel template generator for weekly ticket forecasting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from forecaster.config import ProfileConfig

HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=10)


def _write_sheet(wb: Workbook, title: str, df: pd.DataFrame) -> None:
    ws = wb.create_sheet(title=title)
    cols = list(df.columns)
    for c_idx, col_name in enumerate(cols, start=1):
        cell = ws.cell(row=1, column=c_idx, value=col_name)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
    for r_idx, (_, row) in enumerate(df.iterrows(), start=2):
        for c_idx, col_name in enumerate(cols, start=1):
            val = row[col_name]
            if pd.isna(val):
                val = ""
            ws.cell(row=r_idx, column=c_idx, value=val)
    for c_idx, col_name in enumerate(cols, start=1):
        ws.column_dimensions[get_column_letter(c_idx)].width = max(len(str(col_name)) + 6, 16)
    ws.freeze_panes = "A2"


def write_input_workbook(
    output_path: str | Path,
    history_df: pd.DataFrame,
    future_events_df: pd.DataFrame,
    settings_df: pd.DataFrame,
    type_rules_df: pd.DataFrame,
) -> Path:
    """Write a 4-sheet forecasting input workbook."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook()
    wb.remove(wb.active)
    _write_sheet(wb, "history", history_df)
    _write_sheet(wb, "future_events", future_events_df)
    _write_sheet(wb, "settings", settings_df)
    _write_sheet(wb, "type_rules", type_rules_df)
    wb.save(path)
    return path


def generate_blank_template(profile: ProfileConfig, output_path: str | Path) -> Path:
    """Generate a starter 4-sheet input template pre-populated with profile defaults."""
    history_df = pd.DataFrame(
        [
            {
                "week_start": "2025-01-06",
                "volume": 2000,
                "event_label": "",
                "is_anomaly": "",
                "notes": "Example clean week (Monday date required)",
            },
            {
                "week_start": "2025-01-13",
                "volume": 2850,
                "event_label": "2025 Winter Sale",
                "is_anomaly": "",
                "notes": "Example event week",
            },
        ]
    )
    future_events_df = pd.DataFrame(
        columns=["event_name", "event_type", "start_date", "end_date", "manual_m"]
    )
    settings_df = pd.DataFrame(
        [
            {"parameter": "forecast_start", "value": ""},
            {
                "parameter": "horizons",
                "value": ",".join(str(h) for h in profile.settings.horizons),
            },
            {
                "parameter": "yearly_fourier_order",
                "value": profile.settings.yearly_fourier_order,
            },
            {
                "parameter": "changepoint_prior_scale",
                "value": profile.settings.changepoint_prior_scale,
            },
            {
                "parameter": "seasonality_mode",
                "value": profile.settings.seasonality_mode,
            },
            {"parameter": "m_decay", "value": profile.settings.m_decay},
        ]
    )
    type_rules_df = pd.DataFrame(
        [
            {"keyword": "Winter Sale", "event_type": "Winter Sale"},
            {"keyword": "Black Friday", "event_type": "Black Friday"},
        ]
    )
    return write_input_workbook(
        output_path,
        history_df=history_df,
        future_events_df=future_events_df,
        settings_df=settings_df,
        type_rules_df=type_rules_df,
    )
