"""Main white-box forecasting orchestrator tying baseline and events together."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, List

import numpy as np
import pandas as pd

from forecaster.baseline import (
    backtest_baseline,
    benchmark_models,
    clean_weeks,
    fit_baseline,
    predict_baseline,
)
from forecaster.config import ForecastSettings, ProfileConfig
from forecaster.data_loader import Inputs, ValidationWarning
from forecaster.events import (
    build_occurrences,
    build_recommended_M,
    combine_week_multipliers,
    resolve_event_M,
)


@dataclass
class ForecastResult:
    """Complete output artifacts produced by a single forecast run."""

    profile_name: str
    inputs: Inputs
    history_enriched: pd.DataFrame
    weekly: pd.DataFrame
    horizons: pd.DataFrame
    recommended_M: pd.DataFrame
    occurrences: pd.DataFrame
    resolved_events: pd.DataFrame
    baseline_backtest: pd.DataFrame
    benchmark: pd.DataFrame
    warnings: List[ValidationWarning] = field(default_factory=list)


def run_forecast(
    inputs: Inputs,
    profile: ProfileConfig,
    run_benchmark: bool = True,
    fitter: Callable[[pd.DataFrame, ForecastSettings], object] = fit_baseline,
    predictor: Callable[[object, Iterable[pd.Timestamp]], pd.DataFrame] = predict_baseline,
) -> ForecastResult:
    """Execute the 5-step white-box forecasting pipeline."""
    settings = inputs.settings
    warnings: List[ValidationWarning] = list(inputs.warnings)

    # Step 1 & 2: Clean weeks -> Prophet baseline + clean-week rolling backtest
    clean_df = clean_weeks(inputs.history, min_clean_weeks=settings.min_clean_weeks)
    model = fitter(clean_df, settings)

    hist_base = predictor(model, inputs.history["week_start"])
    history_enriched = inputs.history.merge(
        hist_base, left_on="week_start", right_on="ds", how="left"
    ).drop(columns=["ds"])

    backtest_df = backtest_baseline(
        clean_df,
        settings,
        n_folds=6,
        horizon_weeks=4,
        fitter=fitter,
        predictor=predictor,
    )

    benchmark_df = (
        benchmark_models(
            inputs.history,
            settings,
            n_folds=4,
            horizon_weeks=4,
            fitter=fitter,
            predictor=predictor,
        )
        if run_benchmark
        else pd.DataFrame(columns=["model", "n_folds", "mape", "wape", "mae", "bias"])
    )

    # Step 3: Learn historical event multipliers & recency-weighted recommendations
    occurrences_df = build_occurrences(inputs.history, hist_base)
    recommended_df = build_recommended_M(occurrences_df, decay=settings.m_decay)
    resolved_df, event_warnings = resolve_event_M(inputs.future_events, recommended_df)
    warnings.extend(event_warnings)

    # Step 4: Generate future weekly schedule & apply M
    max_horizon = max(settings.horizons)
    start_dt = pd.to_datetime(settings.forecast_start)
    future_dates = [start_dt + pd.Timedelta(weeks=i) for i in range(max_horizon)]
    future_base = predictor(model, future_dates)

    weekly_rows = []
    for idx, row in future_base.iterrows():
        wk_dt = row["ds"]
        b_val = float(row["baseline"])
        b_lo = float(row["baseline_lower"])
        b_hi = float(row["baseline_upper"])

        if resolved_df.empty:
            active = resolved_df
        else:
            mask = (resolved_df["start_date"] <= wk_dt) & (
                resolved_df["end_date"] >= wk_dt
            )
            active = resolved_df[mask]

        m_val, m_lo, m_hi, overlap_note = combine_week_multipliers(
            active,
            strategy=settings.overlap_strategy,
            max_multiplier=settings.max_multiplier,
        )

        if overlap_note is not None:
            warnings.append(
                ValidationWarning(
                    "WARNING",
                    "overlapping_events",
                    f"Week {wk_dt:%Y-%m-%d}: {len(active)} overlapping events combined via {overlap_note} (M={m_val:.4f}).",
                )
            )

        forecast_val = round(b_val * m_val, 2)
        uplift_val = round(forecast_val - b_val, 2)
        forecast_lo = round(b_lo * m_lo, 2)
        forecast_hi = round(b_hi * m_hi, 2)

        if active.empty:
            ev_names = ""
            ev_sources = "baseline_only"
        else:
            ev_names = " + ".join(active["event_name"].tolist())
            ev_sources = " + ".join(active["m_source"].tolist())

        weekly_rows.append(
            {
                "week_index": idx + 1,
                "week_start": wk_dt,
                "baseline": round(b_val, 2),
                "baseline_lower": round(b_lo, 2),
                "baseline_upper": round(b_hi, 2),
                "active_events": ev_names,
                "m_source": ev_sources,
                "M": round(m_val, 4),
                "forecast": forecast_val,
                "event_uplift": uplift_val,
                "forecast_lower": forecast_lo,
                "forecast_upper": forecast_hi,
            }
        )

    weekly_df = pd.DataFrame(weekly_rows)

    # White-box consistency check: forecast ~= baseline * M and uplift == forecast - baseline
    if not weekly_df.empty:
        recomputed = np.round(weekly_df["baseline"] * weekly_df["M"], 2)
        if not np.allclose(weekly_df["forecast"], recomputed, atol=0.15):
            raise AssertionError("White-box identity violated: forecast != baseline * M")

    # Step 5: Aggregate cumulative horizon summaries
    horizon_rows = []
    for h in sorted(settings.horizons):
        sub = weekly_df.iloc[:h]
        base_sum = float(sub["baseline"].sum())
        fc_sum = float(sub["forecast"].sum())
        uplift_sum = float(sub["event_uplift"].sum())
        lo_sum = float(sub["forecast_lower"].sum())
        hi_sum = float(sub["forecast_upper"].sum())
        horizon_rows.append(
            {
                "horizon_weeks": h,
                "start_date": sub["week_start"].min(),
                "end_date": sub["week_start"].max(),
                "baseline_total": round(base_sum, 1),
                "event_uplift_total": round(uplift_sum, 1),
                "forecast_total": round(fc_sum, 1),
                "uplift_share_pct": round((uplift_sum / fc_sum * 100.0) if fc_sum > 0 else 0.0, 2),
                "staffing_band_lower": round(lo_sum, 1),
                "staffing_band_upper": round(hi_sum, 1),
            }
        )

    horizons_df = pd.DataFrame(horizon_rows)

    return ForecastResult(
        profile_name=profile.name,
        inputs=inputs,
        history_enriched=history_enriched,
        weekly=weekly_df,
        horizons=horizons_df,
        recommended_M=recommended_df,
        occurrences=occurrences_df,
        resolved_events=resolved_df,
        baseline_backtest=backtest_df,
        benchmark=benchmark_df,
        warnings=warnings,
    )
