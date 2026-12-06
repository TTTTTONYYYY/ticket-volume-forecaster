"""Prophet baseline modeling, clean-week rolling backtest, and 3-way benchmark."""

from __future__ import annotations

import logging
from typing import Callable, Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from prophet import Prophet

from forecaster.config import ForecastSettings
from forecaster.events import (
    build_occurrences,
    build_recommended_M,
    combine_week_multipliers,
)

# Silence noisy Prophet / cmdstanpy informational logging during runs and tests.
for _logger_name in ("prophet", "cmdstanpy"):
    logging.getLogger(_logger_name).setLevel(logging.WARNING)


def clean_weeks(history_df: pd.DataFrame, min_clean_weeks: int = 20) -> pd.DataFrame:
    """Filter historical rows to clean weeks (non-event, non-anomaly)."""
    clean_df = history_df[history_df["week_category"] == "clean"].copy()
    clean_df = clean_df.sort_values("week_start").reset_index(drop=True)
    if len(clean_df) < min_clean_weeks:
        raise ValueError(
            f"Only {len(clean_df)} clean weeks available; at least {min_clean_weeks} required."
        )
    return clean_df


def fit_baseline(clean_df: pd.DataFrame, settings: ForecastSettings) -> Prophet:
    """Fit Prophet baseline model exclusively on clean weeks."""
    train_df = clean_df[["week_start", "volume"]].rename(
        columns={"week_start": "ds", "volume": "y"}
    )
    model = Prophet(
        growth="linear",
        weekly_seasonality=False,
        daily_seasonality=False,
        yearly_seasonality=False,
        seasonality_mode=settings.seasonality_mode,
        changepoint_prior_scale=settings.changepoint_prior_scale,
        interval_width=settings.interval_width,
    )
    model.add_seasonality(
        name="yearly",
        period=365.25,
        fourier_order=settings.yearly_fourier_order,
    )
    model.fit(train_df)
    return model


def predict_baseline(model: Prophet, dates: Iterable[pd.Timestamp]) -> pd.DataFrame:
    """Predict natural baseline and prediction intervals for given dates."""
    future = pd.DataFrame({"ds": pd.to_datetime(list(dates))})
    pred = model.predict(future)
    out = pd.DataFrame(
        {
            "ds": pred["ds"],
            "baseline": np.clip(pred["yhat"].to_numpy(dtype=float), 0.0, None),
            "baseline_lower": np.clip(
                pred["yhat_lower"].to_numpy(dtype=float), 0.0, None
            ),
            "baseline_upper": np.clip(
                pred["yhat_upper"].to_numpy(dtype=float), 0.0, None
            ),
        }
    )
    return out


def compute_error_metrics(actual: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    """Compute MAPE, WAPE, MAE, and Bias (pred - actual) / actual."""
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    abs_err = np.abs(pred - actual)

    nonzero = actual > 0
    mape = float(np.mean(abs_err[nonzero] / actual[nonzero]) * 100.0) if nonzero.any() else 0.0
    total_actual = float(actual.sum())
    wape = float(abs_err.sum() / total_actual * 100.0) if total_actual > 0 else 0.0
    mae = float(np.mean(abs_err))
    bias = float((pred.sum() - actual.sum()) / total_actual * 100.0) if total_actual > 0 else 0.0
    return {
        "mape": round(mape, 2),
        "wape": round(wape, 2),
        "mae": round(mae, 2),
        "bias": round(bias, 2),
    }


def backtest_baseline(
    clean_df: pd.DataFrame,
    settings: ForecastSettings,
    n_folds: int = 6,
    horizon_weeks: int = 4,
    fitter: Callable[[pd.DataFrame, ForecastSettings], object] = fit_baseline,
    predictor: Callable[[object, Iterable[pd.Timestamp]], pd.DataFrame] = predict_baseline,
) -> pd.DataFrame:
    """Run rolling-origin backtest strictly on clean weeks (4-week cumulative)."""
    clean_sorted = clean_df.sort_values("week_start").reset_index(drop=True)
    n_total = len(clean_sorted)
    min_train = settings.min_clean_weeks

    # Select equally spaced fold end indices leaving room for horizon_weeks.
    max_cutoff_idx = n_total - horizon_weeks
    if max_cutoff_idx <= min_train:
        return pd.DataFrame(
            columns=[
                "fold",
                "train_end",
                "test_start",
                "test_end",
                "actual_sum",
                "pred_sum",
                "mape",
                "wape",
                "mae",
                "bias",
            ]
        )

    possible_cutoffs = list(range(min_train, max_cutoff_idx + 1, horizon_weeks))
    selected_cutoffs = possible_cutoffs[-n_folds:]

    fold_rows = []
    for fold_num, cutoff_idx in enumerate(selected_cutoffs, start=1):
        train_slice = clean_sorted.iloc[:cutoff_idx]
        test_slice = clean_sorted.iloc[cutoff_idx : cutoff_idx + horizon_weeks]

        model = fitter(train_slice, settings)
        pred_df = predictor(model, test_slice["week_start"])

        actual_sum = float(test_slice["volume"].sum())
        pred_sum = float(pred_df["baseline"].sum())
        metrics = compute_error_metrics(
            np.array([actual_sum]), np.array([pred_sum])
        )
        fold_rows.append(
            {
                "fold": fold_num,
                "train_end": train_slice["week_start"].max(),
                "test_start": test_slice["week_start"].min(),
                "test_end": test_slice["week_start"].max(),
                "actual_sum": round(actual_sum, 2),
                "pred_sum": round(pred_sum, 2),
                **metrics,
            }
        )

    return pd.DataFrame(fold_rows)


def _seasonal_naive_predict(
    train_non_anom: pd.DataFrame, test_dates: pd.Series
) -> np.ndarray:
    """Predict each target week using 52-week-ago volume (or latest median fallback)."""
    lookup = train_non_anom.set_index("week_start")["volume"].to_dict()
    fallback = float(train_non_anom["volume"].tail(4).mean())
    preds = []
    for dt in test_dates:
        yoy_dt = dt - pd.Timedelta(weeks=52)
        if yoy_dt in lookup:
            preds.append(float(lookup[yoy_dt]))
        else:
            # Find nearest prior week within ±14 days
            candidates = [
                v
                for k, v in lookup.items()
                if abs((k - yoy_dt).days) <= 14
            ]
            preds.append(float(np.mean(candidates)) if candidates else fallback)
    return np.asarray(preds, dtype=float)


def benchmark_models(
    history_df: pd.DataFrame,
    settings: ForecastSettings,
    n_folds: int = 4,
    horizon_weeks: int = 4,
    fitter: Callable[[pd.DataFrame, ForecastSettings], object] = fit_baseline,
    predictor: Callable[[object, Iterable[pd.Timestamp]], pd.DataFrame] = predict_baseline,
) -> pd.DataFrame:
    """Leak-free rolling comparison across non-anomaly weeks (including event weeks)."""
    non_anom = history_df[history_df["week_category"] != "anomaly"].sort_values("week_start").reset_index(drop=True)
    if len(non_anom) < 60:
        return pd.DataFrame(
            columns=["model", "n_folds", "mape", "wape", "mae", "bias"]
        )

    # Prefer folds that contain at least one event week if possible, spaced from the tail.
    step = horizon_weeks
    candidate_starts = []
    for start_idx in range(len(non_anom) - horizon_weeks, 52, -step):
        window = non_anom.iloc[start_idx : start_idx + horizon_weeks]
        prior = non_anom.iloc[:start_idx]
        if (prior["week_category"] == "clean").sum() >= settings.min_clean_weeks:
            candidate_starts.append((start_idx, bool((window["week_category"] == "event").any())))

    # Pick up to n_folds, prioritizing windows with events so the comparison tests event handling.
    event_windows = [idx for idx, has_ev in candidate_starts if has_ev]
    clean_windows = [idx for idx, has_ev in candidate_starts if not has_ev]
    selected = sorted((event_windows[:n_folds] + clean_windows)[:n_folds])

    if not selected:
        return pd.DataFrame(
            columns=["model", "n_folds", "mape", "wape", "mae", "bias"]
        )

    records: Dict[str, Tuple[list, list]] = {
        "Seasonal Naive (YoY 52w)": ([], []),
        "Pure Prophet (Unsplit)": ([], []),
        "White-Box Baseline × M": ([], []),
    }

    for start_idx in selected:
        train_all = non_anom.iloc[:start_idx].copy()
        test_win = non_anom.iloc[start_idx : start_idx + horizon_weeks].copy()
        actual_sum = float(test_win["volume"].sum())

        # 1. Seasonal Naive (YoY)
        naive_preds = _seasonal_naive_predict(train_all, test_win["week_start"])
        records["Seasonal Naive (YoY 52w)"][0].append(actual_sum)
        records["Seasonal Naive (YoY 52w)"][1].append(float(naive_preds.sum()))

        # 2. Pure Prophet trained on all non-anomaly weeks (clean + event mixed)
        unsplit_model = fitter(train_all, settings)
        unsplit_pred = predictor(unsplit_model, test_win["week_start"])
        records["Pure Prophet (Unsplit)"][0].append(actual_sum)
        records["Pure Prophet (Unsplit)"][1].append(float(unsplit_pred["baseline"].sum()))

        # 3. White-Box Baseline × M (leak-free: learns baseline & M strictly from train_all)
        train_clean = train_all[train_all["week_category"] == "clean"].copy()
        wb_model = fitter(train_clean, settings)
        train_base = predictor(wb_model, train_all["week_start"])
        occ_df = build_occurrences(train_all, train_base)
        rec_df = build_recommended_M(occ_df, settings.m_decay)
        rec_map = rec_df.set_index("event_type")["recommended_M"].to_dict() if not rec_df.empty else {}

        test_base = predictor(wb_model, test_win["week_start"]).set_index("ds")
        wb_week_preds = []
        for _, row in test_win.iterrows():
            b_val = float(test_base.loc[row["week_start"], "baseline"])
            if row["week_category"] == "event":
                m_val = float(rec_map.get(row["event_type"], 1.0))
            else:
                m_val = 1.0
            wb_week_preds.append(b_val * m_val)
        records["White-Box Baseline × M"][0].append(actual_sum)
        records["White-Box Baseline × M"][1].append(float(sum(wb_week_preds)))

    summary_rows = []
    for model_name, (acts, preds) in records.items():
        metrics = compute_error_metrics(np.array(acts), np.array(preds))
        summary_rows.append(
            {
                "model": model_name,
                "n_folds": len(acts),
                **metrics,
            }
        )

    return pd.DataFrame(summary_rows)
