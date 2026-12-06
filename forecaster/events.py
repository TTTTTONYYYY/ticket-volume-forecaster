"""Historical event multiplier learning, recency weighting, and resolution."""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd

from forecaster.data_loader import ValidationWarning


def build_occurrences(
    history_df: pd.DataFrame, baseline_df: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate historical event weeks into event occurrences and compute actual M."""
    merged = history_df.merge(
        baseline_df[["ds", "baseline"]],
        left_on="week_start",
        right_on="ds",
        how="left",
    )
    events_only = merged[merged["week_category"] == "event"].copy()
    if events_only.empty:
        return pd.DataFrame(
            columns=[
                "event_label",
                "event_type",
                "year",
                "start_date",
                "end_date",
                "n_weeks",
                "actual_sum",
                "baseline_sum",
                "M",
            ]
        )

    rows = []
    for (label, etype), grp in events_only.groupby(["event_label", "event_type"], sort=False):
        actual_sum = float(grp["volume"].sum())
        baseline_sum = float(grp["baseline"].sum())
        m_val = actual_sum / baseline_sum if baseline_sum > 0 else 1.0
        rows.append(
            {
                "event_label": label,
                "event_type": etype,
                "year": int(grp["week_start"].dt.year.max()),
                "start_date": grp["week_start"].min(),
                "end_date": grp["week_start"].max(),
                "n_weeks": int(len(grp)),
                "actual_sum": round(actual_sum, 2),
                "baseline_sum": round(baseline_sum, 2),
                "M": round(m_val, 4),
            }
        )

    return pd.DataFrame(rows).sort_values("start_date").reset_index(drop=True)


def build_recommended_M(occurrences_df: pd.DataFrame, decay: float) -> pd.DataFrame:
    """Compute recency-weighted recommended M per event_type."""
    if occurrences_df.empty:
        return pd.DataFrame(
            columns=[
                "event_type",
                "n_occurrences",
                "recommended_M",
                "min_M",
                "max_M",
                "latest_M",
                "confidence",
            ]
        )

    rows = []
    for etype, grp in occurrences_df.groupby("event_type"):
        grp_sorted = grp.sort_values("start_date")
        max_year = int(grp_sorted["year"].max())
        weights = decay ** (max_year - grp_sorted["year"])
        rec_m = float((grp_sorted["M"] * weights).sum() / weights.sum())
        n_occ = int(len(grp_sorted))
        if n_occ >= 3:
            confidence = "high"
        elif n_occ == 2:
            confidence = "medium"
        else:
            confidence = "low_single_sample"

        rows.append(
            {
                "event_type": etype,
                "n_occurrences": n_occ,
                "recommended_M": round(rec_m, 4),
                "min_M": round(float(grp_sorted["M"].min()), 4),
                "max_M": round(float(grp_sorted["M"].max()), 4),
                "latest_M": round(float(grp_sorted["M"].iloc[-1]), 4),
                "confidence": confidence,
            }
        )

    return pd.DataFrame(rows).sort_values("event_type").reset_index(drop=True)


def resolve_event_M(
    future_events_df: pd.DataFrame, recommended_df: pd.DataFrame
) -> Tuple[pd.DataFrame, List[ValidationWarning]]:
    """Resolve final M for future events via 3-tier priority: manual > recommended > 1.0."""
    warnings: List[ValidationWarning] = []
    if future_events_df.empty:
        return (
            pd.DataFrame(
                columns=[
                    "event_name",
                    "event_type",
                    "start_date",
                    "end_date",
                    "final_M",
                    "m_lower",
                    "m_upper",
                    "m_source",
                    "confidence",
                ]
            ),
            warnings,
        )

    rec_lookup = (
        recommended_df.set_index("event_type").to_dict("index")
        if not recommended_df.empty
        else {}
    )

    resolved_rows = []
    for _, row in future_events_df.iterrows():
        ename = row["event_name"]
        etype = row["event_type"]
        manual_m = row["manual_m"]
        rec_info = rec_lookup.get(etype)

        if manual_m is not None and pd.notna(manual_m):
            final_m = float(manual_m)
            m_lower = round(max(1.0 if final_m >= 1.0 else 0.1, final_m * 0.90), 4)
            m_upper = round(final_m * 1.10, 4)
            source = "manual"
            confidence = "manual_override"
        elif rec_info is not None:
            final_m = float(rec_info["recommended_M"])
            m_lower = float(rec_info["min_M"])
            m_upper = float(rec_info["max_M"])
            source = "recommended"
            confidence = str(rec_info["confidence"])
            if confidence == "low_single_sample":
                warnings.append(
                    ValidationWarning(
                        "INFO",
                        "single_sample_multiplier",
                        f"Future event '{ename}' (type '{etype}') uses recommended M={final_m:.2f} learned from only 1 historical occurrence.",
                    )
                )
        else:
            final_m = 1.0
            m_lower = 1.0
            m_upper = 1.0
            source = "fallback_1.0"
            confidence = "unseen_event_type"
            warnings.append(
                ValidationWarning(
                    "INFO",
                    "unseen_event_fallback",
                    f"Future event '{ename}' (type '{etype}') has no historical record or manual M; falling back to M=1.0.",
                )
            )

        resolved_rows.append(
            {
                "event_name": ename,
                "event_type": etype,
                "start_date": row["start_date"],
                "end_date": row["end_date"],
                "final_M": round(final_m, 4),
                "m_lower": round(m_lower, 4),
                "m_upper": round(m_upper, 4),
                "m_source": source,
                "confidence": confidence,
            }
        )

    return pd.DataFrame(resolved_rows), warnings


def combine_week_multipliers(
    active_events: pd.DataFrame,
    strategy: str = "capped_multiply",
    max_multiplier: float = 2.50,
) -> Tuple[float, float, float, str | None]:
    """Combine multipliers when one or more future events cover a week."""
    if active_events.empty:
        return 1.0, 1.0, 1.0, None

    if len(active_events) == 1:
        row = active_events.iloc[0]
        return float(row["final_M"]), float(row["m_lower"]), float(row["m_upper"]), None

    if strategy == "max":
        idx = active_events["final_M"].idxmax()
        row = active_events.loc[idx]
        return (
            float(row["final_M"]),
            float(row["m_lower"]),
            float(row["m_upper"]),
            "overlap_resolved_by_max",
        )

    raw_m = float(active_events["final_M"].prod())
    raw_lo = float(active_events["m_lower"].prod())
    raw_hi = float(active_events["m_upper"].prod())

    if strategy == "multiply":
        return round(raw_m, 4), round(raw_lo, 4), round(raw_hi, 4), "overlap_multiplied"

    # capped_multiply
    capped_m = min(raw_m, max_multiplier)
    capped_hi = min(raw_hi, max_multiplier)
    capped_lo = min(raw_lo, capped_m)
    note = (
        f"overlap_capped_at_{max_multiplier:.2f}"
        if raw_m > max_multiplier
        else "overlap_multiplied"
    )
    return round(capped_m, 4), round(capped_lo, 4), round(capped_hi, 4), note
