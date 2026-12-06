"""Excel input loader, schema normalization, and non-blocking data validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from forecaster.config import ForecastSettings, ProfileConfig

SHEET_ALIASES: Dict[str, List[str]] = {
    "history": ["history", "历史周度数据"],
    "future_events": ["future_events", "未来事件"],
    "settings": ["settings", "预测设置"],
    "type_rules": ["type_rules", "类型识别规则"],
}

HISTORY_COL_ALIASES: Dict[str, List[str]] = {
    "week_start": ["week_start", "周起始日期", "周一日期", "日期", "ds"],
    "volume": ["volume", "工单量", "实际工单", "y"],
    "event_label": ["event_label", "事件", "事件标注"],
    "is_anomaly": ["is_anomaly", "是否异常"],
    "notes": ["notes", "备注"],
}

FUTURE_COL_ALIASES: Dict[str, List[str]] = {
    "event_name": ["event_name", "事件名称"],
    "event_type": ["event_type", "事件类型", "类型"],
    "start_date": ["start_date", "开始周一", "开始日期"],
    "end_date": ["end_date", "结束周一", "结束日期"],
    "manual_m": ["manual_m", "手填M", "人工M", "M值"],
}

RULE_COL_ALIASES: Dict[str, List[str]] = {
    "keyword": ["keyword", "关键词"],
    "event_type": ["event_type", "事件类型", "类型"],
}

SETTING_KEY_ALIASES: Dict[str, str] = {
    "forecast_start": "forecast_start",
    "预测起始周一": "forecast_start",
    "horizons": "horizons",
    "预测档位(周)": "horizons",
    "预测档位": "horizons",
    "yearly_fourier_order": "yearly_fourier_order",
    "年季节性阶数": "yearly_fourier_order",
    "changepoint_prior_scale": "changepoint_prior_scale",
    "趋势灵敏度": "changepoint_prior_scale",
    "seasonality_mode": "seasonality_mode",
    "季节性模式": "seasonality_mode",
    "m_decay": "m_decay",
    "m近期衰减": "m_decay",
    "M近期衰减": "m_decay",
    "overlap_strategy": "overlap_strategy",
    "max_multiplier": "max_multiplier",
    "min_clean_weeks": "min_clean_weeks",
}

TRUTHY_FLAGS = {"1", "true", "yes", "y", "是"}


@dataclass
class ValidationWarning:
    """Non-blocking validation warning surfaced to the output workbook."""

    level: str
    category: str
    message: str


@dataclass
class Inputs:
    """Normalized and validated forecasting inputs."""

    history: pd.DataFrame
    future_events: pd.DataFrame
    settings: ForecastSettings
    type_rules: pd.DataFrame
    warnings: List[ValidationWarning] = field(default_factory=list)


def _find_sheet(excel_file: pd.ExcelFile, logical_name: str) -> str | None:
    for candidate in SHEET_ALIASES[logical_name]:
        if candidate in excel_file.sheet_names:
            return candidate
    return None


def _rename_columns(df: pd.DataFrame, alias_map: Dict[str, List[str]]) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    col_mapping: Dict[str, str] = {}
    for canonical, candidates in alias_map.items():
        for cand in candidates:
            if cand in df.columns:
                col_mapping[cand] = canonical
                break
    return df.rename(columns=col_mapping)


def _parse_bool_flag(val: Any) -> bool:
    if pd.isna(val):
        return False
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in TRUTHY_FLAGS


def _clean_str(val: Any) -> str:
    if pd.isna(val):
        return ""
    return str(val).strip()


def _match_event_type(label: str, rules_df: pd.DataFrame) -> str:
    if not label:
        return ""
    label_lower = label.lower()
    for _, row in rules_df.iterrows():
        kw = _clean_str(row.get("keyword"))
        if kw and kw.lower() in label_lower:
            return _clean_str(row.get("event_type")) or label
    return label


def _parse_settings(
    raw_df: pd.DataFrame | None, base_settings: ForecastSettings
) -> ForecastSettings:
    params: Dict[str, Any] = {
        "forecast_start": base_settings.forecast_start,
        "horizons": list(base_settings.horizons),
        "yearly_fourier_order": base_settings.yearly_fourier_order,
        "changepoint_prior_scale": base_settings.changepoint_prior_scale,
        "seasonality_mode": base_settings.seasonality_mode,
        "m_decay": base_settings.m_decay,
        "min_clean_weeks": base_settings.min_clean_weeks,
        "overlap_strategy": base_settings.overlap_strategy,
        "max_multiplier": base_settings.max_multiplier,
        "interval_width": base_settings.interval_width,
    }

    if raw_df is not None and not raw_df.empty:
        cols = [str(c).strip() for c in raw_df.columns]
        raw_df = raw_df.copy()
        raw_df.columns = cols
        key_col = "parameter" if "parameter" in cols else cols[0]
        val_col = "value" if "value" in cols else cols[1]
        for _, row in raw_df.iterrows():
            raw_key = _clean_str(row.get(key_col))
            raw_val = row.get(val_col)
            if not raw_key or pd.isna(raw_val):
                continue
            mapped_key = SETTING_KEY_ALIASES.get(raw_key, SETTING_KEY_ALIASES.get(raw_key.lower()))
            if not mapped_key:
                continue
            if mapped_key == "forecast_start":
                ts = pd.to_datetime(raw_val, errors="coerce")
                if pd.notna(ts):
                    params["forecast_start"] = ts.strftime("%Y-%m-%d")
            elif mapped_key == "horizons":
                parts = [p.strip() for p in str(raw_val).replace("，", ",").split(",") if p.strip()]
                params["horizons"] = [int(float(p)) for p in parts]
            elif mapped_key in ("yearly_fourier_order", "min_clean_weeks"):
                params[mapped_key] = int(float(raw_val))
            elif mapped_key in ("changepoint_prior_scale", "m_decay", "max_multiplier"):
                params[mapped_key] = float(raw_val)
            elif mapped_key in ("seasonality_mode", "overlap_strategy"):
                params[mapped_key] = str(raw_val).strip().lower()

    settings = ForecastSettings(**params)
    settings.validate()
    return settings


def load_inputs(xlsx_path: str | Path, profile: ProfileConfig) -> Inputs:
    """Read, normalize, and validate an input Excel workbook."""
    path = Path(xlsx_path)
    if not path.exists():
        raise FileNotFoundError(f"Input workbook not found: {path}")

    warnings: List[ValidationWarning] = []
    excel_file = pd.ExcelFile(path, engine="openpyxl")

    # 1. Type rules
    rules_sheet = _find_sheet(excel_file, "type_rules")
    if rules_sheet:
        rules_df = _rename_columns(excel_file.parse(rules_sheet), RULE_COL_ALIASES)
        if "keyword" not in rules_df.columns or "event_type" not in rules_df.columns:
            rules_df = pd.DataFrame(columns=["keyword", "event_type"])
        else:
            rules_df = rules_df[["keyword", "event_type"]].dropna(how="all")
    else:
        rules_df = pd.DataFrame(columns=["keyword", "event_type"])

    # 2. Settings
    settings_sheet = _find_sheet(excel_file, "settings")
    settings_df = excel_file.parse(settings_sheet) if settings_sheet else None
    settings = _parse_settings(settings_df, profile.settings)

    # 3. History
    history_sheet = _find_sheet(excel_file, "history")
    if not history_sheet:
        raise ValueError(f"Missing 'history' sheet in {path}")
    raw_hist = _rename_columns(excel_file.parse(history_sheet), HISTORY_COL_ALIASES)
    if "week_start" not in raw_hist.columns or "volume" not in raw_hist.columns:
        raise ValueError("History sheet must include 'week_start' and 'volume' columns")

    for optional_col in ("event_label", "is_anomaly", "notes"):
        if optional_col not in raw_hist.columns:
            raw_hist[optional_col] = ""

    valid_rows = []
    for idx, row in raw_hist.iterrows():
        row_num = int(idx) + 2
        dt = pd.to_datetime(row["week_start"], errors="coerce")
        if pd.isna(dt):
            warnings.append(
                ValidationWarning(
                    "WARNING", "invalid_date", f"History row {row_num}: invalid date skipped."
                )
            )
            continue
        vol = pd.to_numeric(row["volume"], errors="coerce")
        if pd.isna(vol):
            warnings.append(
                ValidationWarning(
                    "WARNING",
                    "missing_volume",
                    f"History row {row_num} ({dt.strftime('%Y-%m-%d')}): empty or non-numeric volume skipped.",
                )
            )
            continue
        if dt.weekday() != 0:
            warnings.append(
                ValidationWarning(
                    "WARNING",
                    "non_monday_date",
                    f"History row {row_num} ({dt.strftime('%Y-%m-%d')}): date is not a Monday.",
                )
            )

        event_label = _clean_str(row["event_label"])
        is_anomaly = _parse_bool_flag(row["is_anomaly"])
        if is_anomaly and event_label:
            warnings.append(
                ValidationWarning(
                    "INFO",
                    "anomaly_overrides_event",
                    f"Week {dt.strftime('%Y-%m-%d')}: marked as anomaly with event '{event_label}'; excluded from baseline and M.",
                )
            )

        event_type = "" if is_anomaly else _match_event_type(event_label, rules_df)
        if is_anomaly:
            week_category = "anomaly"
        elif event_label:
            week_category = "event"
        else:
            week_category = "clean"

        valid_rows.append(
            {
                "week_start": dt.normalize(),
                "volume": float(vol),
                "event_label": event_label,
                "event_type": event_type,
                "is_anomaly": is_anomaly,
                "week_category": week_category,
                "notes": _clean_str(row["notes"]),
            }
        )

    history_df = pd.DataFrame(valid_rows)
    if history_df.empty:
        raise ValueError("No valid historical rows found after parsing.")

    history_df = history_df.sort_values("week_start").reset_index(drop=True)

    # Check 7-day spacing
    diffs = history_df["week_start"].diff().dt.days
    for idx, diff_days in diffs.items():
        if pd.isna(diff_days):
            continue
        dt_str = history_df.loc[idx, "week_start"].strftime("%Y-%m-%d")
        if diff_days == 0:
            warnings.append(
                ValidationWarning(
                    "WARNING",
                    "duplicate_week",
                    f"Duplicate week_start detected at {dt_str}.",
                )
            )
        elif diff_days != 7:
            warnings.append(
                ValidationWarning(
                    "WARNING",
                    "non_weekly_gap",
                    f"Gap of {int(diff_days)} days before {dt_str} (expected 7 days).",
                )
            )

    clean_count = int((history_df["week_category"] == "clean").sum())
    if clean_count < 78:
        warnings.append(
            ValidationWarning(
                "INFO",
                "short_history_span",
                f"Only {clean_count} clean weeks available (<78); yearly seasonality relies on fewer than 1.5 full cycles.",
            )
        )

    if settings.forecast_start is None:
        next_monday = history_df["week_start"].max() + pd.Timedelta(days=7)
        settings.forecast_start = next_monday.strftime("%Y-%m-%d")

    # 4. Future events
    future_sheet = _find_sheet(excel_file, "future_events")
    if future_sheet:
        raw_future = _rename_columns(excel_file.parse(future_sheet), FUTURE_COL_ALIASES)
    else:
        raw_future = pd.DataFrame(
            columns=["event_name", "event_type", "start_date", "end_date", "manual_m"]
        )

    future_rows = []
    for idx, row in raw_future.iterrows():
        event_name = _clean_str(row.get("event_name"))
        if not event_name:
            continue
        start_dt = pd.to_datetime(row.get("start_date"), errors="coerce")
        end_dt = pd.to_datetime(row.get("end_date"), errors="coerce")
        if pd.isna(start_dt) or pd.isna(end_dt):
            warnings.append(
                ValidationWarning(
                    "WARNING",
                    "invalid_future_event_date",
                    f"Future event '{event_name}' has invalid start/end date and was skipped.",
                )
            )
            continue
        if end_dt < start_dt:
            warnings.append(
                ValidationWarning(
                    "WARNING",
                    "inverted_future_event_dates",
                    f"Future event '{event_name}' has end_date < start_date ({end_dt:%Y-%m-%d} < {start_dt:%Y-%m-%d}) and was skipped.",
                )
            )
            continue
        event_type = _clean_str(row.get("event_type")) or _match_event_type(event_name, rules_df)
        manual_m_raw = pd.to_numeric(row.get("manual_m"), errors="coerce")
        manual_m = float(manual_m_raw) if pd.notna(manual_m_raw) else None
        future_rows.append(
            {
                "event_name": event_name,
                "event_type": event_type,
                "start_date": start_dt.normalize(),
                "end_date": end_dt.normalize(),
                "manual_m": manual_m,
            }
        )

    future_df = pd.DataFrame(
        future_rows,
        columns=["event_name", "event_type", "start_date", "end_date", "manual_m"],
    )

    return Inputs(
        history=history_df,
        future_events=future_df,
        settings=settings,
        type_rules=rules_df.reset_index(drop=True),
        warnings=warnings,
    )
