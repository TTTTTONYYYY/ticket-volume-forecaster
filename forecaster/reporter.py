"""Chart rendering and 8-sheet formatted Excel workbook export."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from forecaster.forecaster import ForecastResult

HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True, size=10)
TITLE_FONT = Font(color="1F4E78", bold=True, size=13)
SUBTITLE_FONT = Font(color="595959", italic=True, size=10)


def _style_chart_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#B0BEC5")


def render_charts(result: ForecastResult, out_dir: Path) -> Dict[str, Path]:
    """Generate overview, future stacked forecast, and backtest/benchmark PNGs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    hist = result.history_enriched
    weekly = result.weekly
    bt = result.baseline_backtest
    bench = result.benchmark

    # 1. Overview chart
    fig, ax = plt.subplots(figsize=(11.5, 4.8), dpi=150)
    non_anom = hist[hist["week_category"] != "anomaly"]
    ax.plot(
        non_anom["week_start"],
        non_anom["volume"],
        color="#607D8B",
        linewidth=1.6,
        label="Historical Actuals (Non-Anomaly)",
        zorder=2,
    )
    ax.plot(
        hist["week_start"],
        hist["baseline"],
        color="#1565C0",
        linestyle="--",
        linewidth=1.5,
        label="Prophet Baseline (Clean Weeks Fit)",
        zorder=3,
    )

    ev_pts = hist[hist["week_category"] == "event"]
    if not ev_pts.empty:
        ax.scatter(
            ev_pts["week_start"],
            ev_pts["volume"],
            color="#EF6C00",
            s=36,
            zorder=4,
            label="Event Weeks (Used to Learn M)",
        )

    anom_pts = hist[hist["week_category"] == "anomaly"]
    if not anom_pts.empty:
        ax.scatter(
            anom_pts["week_start"],
            anom_pts["volume"],
            color="#C62828",
            marker="x",
            s=55,
            linewidths=1.8,
            zorder=5,
            label="Anomaly Weeks (Excluded)",
        )

    if not weekly.empty:
        ax.plot(
            weekly["week_start"],
            weekly["baseline"],
            color="#1565C0",
            linestyle=":",
            linewidth=1.4,
            alpha=0.85,
            label="Future Baseline",
            zorder=3,
        )
        ax.plot(
            weekly["week_start"],
            weekly["forecast"],
            color="#2E7D32",
            linewidth=2.2,
            marker="o",
            markersize=4,
            label="Future Forecast (Baseline × M)",
            zorder=5,
        )
        ax.fill_between(
            weekly["week_start"],
            weekly["forecast_lower"],
            weekly["forecast_upper"],
            color="#66BB6A",
            alpha=0.22,
            label="Staffing Range (Lower–Upper)",
            zorder=1,
        )
        ax.axvline(
            weekly["week_start"].min(),
            color="#90A4AE",
            linestyle="-.",
            linewidth=1.0,
        )

    ax.set_title(
        f"[{result.profile_name}] White-Box Weekly Ticket Forecast Overview",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_ylabel("Weekly Tickets")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    _style_chart_axes(ax)
    ax.legend(loc="upper left", ncol=2, fontsize=8.5, frameon=True, framealpha=0.9)
    fig.tight_layout()
    overview_path = out_dir / "chart_overview.png"
    fig.savefig(overview_path)
    plt.close(fig)
    paths["overview"] = overview_path

    # 2. Future weekly stacked bar chart
    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=150)
    if not weekly.empty:
        x_idx = np.arange(len(weekly))
        labels = [d.strftime("%m-%d") for d in weekly["week_start"]]
        base_vals = weekly["baseline"].to_numpy()
        uplift_vals = np.clip(weekly["event_uplift"].to_numpy(), 0.0, None)

        ax.bar(x_idx, base_vals, color="#1E88E5", width=0.62, label="Natural Baseline")
        ax.bar(
            x_idx,
            uplift_vals,
            bottom=base_vals,
            color="#FB8C00",
            width=0.62,
            label="Event Uplift (Baseline × (M - 1))",
        )

        for i, row in weekly.iterrows():
            total_h = float(row["forecast"])
            if float(row["M"]) != 1.0:
                ax.text(
                    i,
                    total_h + max(base_vals.max() * 0.025, 25),
                    f"M={row['M']:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                    color="#E65100",
                )
            else:
                ax.text(
                    i,
                    total_h + max(base_vals.max() * 0.015, 15),
                    f"{total_h:,.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color="#37474F",
                )

        ax.set_xticks(x_idx)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
        ax.set_ylim(0, max(weekly["forecast"].max() * 1.18, 100))

    ax.set_title(
        f"[{result.profile_name}] Future Weekly Decomposition (Baseline + Event Uplift)",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_ylabel("Forecasted Tickets")
    ax.set_xlabel("Forecast Week Start (MM-DD)")
    _style_chart_axes(ax)
    ax.legend(loc="upper right", fontsize=9, frameon=True)
    fig.tight_layout()
    future_path = out_dir / "chart_future_forecast.png"
    fig.savefig(future_path)
    plt.close(fig)
    paths["future"] = future_path

    # 3. Backtest & 3-way Benchmark chart
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)

    ax_left = axes[0]
    if not bt.empty:
        fold_labels = [f"Fold {int(f)}" for f in bt["fold"]]
        bars = ax_left.bar(fold_labels, bt["mape"], color="#42A5F5", width=0.55)
        mean_mape = float(bt["mape"].mean())
        ax_left.axhline(
            mean_mape,
            color="#D32F2F",
            linestyle="--",
            linewidth=1.5,
            label=f"Mean MAPE: {mean_mape:.2f}%",
        )
        for bar, val in zip(bars, bt["mape"]):
            ax_left.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.4,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax_left.set_ylim(0, max(bt["mape"].max() * 1.25, 10))
        ax_left.legend(loc="upper right", fontsize=8.5)
    ax_left.set_title("Clean-Week Rolling Backtest (4w Cumulative MAPE)", fontsize=10.5, fontweight="bold")
    ax_left.set_ylabel("MAPE (%)")
    _style_chart_axes(ax_left)

    ax_right = axes[1]
    if not bench.empty:
        x_m = np.arange(len(bench))
        w = 0.34
        b1 = ax_right.bar(x_m - w / 2, bench["mape"], width=w, color="#5C6BC0", label="MAPE (%)")
        b2 = ax_right.bar(x_m + w / 2, bench["wape"], width=w, color="#26A69A", label="WAPE (%)")
        for bar_grp in (b1, b2):
            for bar in bar_grp:
                ax_right.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.4,
                    f"{bar.get_height():.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        short_names = [
            m.replace(" (YoY 52w)", "\n(YoY 52w)").replace(" (Unsplit)", "\n(Unsplit)").replace(" Baseline × M", "\nBaseline × M")
            for m in bench["model"]
        ]
        ax_right.set_xticks(x_m)
        ax_right.set_xticklabels(short_names, fontsize=8.5)
        ax_right.set_ylim(0, max(bench[["mape", "wape"]].max().max() * 1.25, 10))
        ax_right.legend(loc="upper right", fontsize=8.5)
    ax_right.set_title("Leak-Free Benchmark (Includes Event Weeks)", fontsize=10.5, fontweight="bold")
    ax_right.set_ylabel("Error (%)")
    _style_chart_axes(ax_right)

    fig.tight_layout()
    bt_path = out_dir / "chart_backtest.png"
    fig.savefig(bt_path)
    plt.close(fig)
    paths["backtest"] = bt_path

    return paths


def _write_dataframe_sheet(
    wb: Workbook,
    title: str,
    df: pd.DataFrame,
    empty_message: str = "No records.",
) -> None:
    ws = wb.create_sheet(title=title)
    if df.empty:
        ws["A1"] = empty_message
        ws["A1"].font = SUBTITLE_FONT
        return

    headers = list(df.columns)
    for col_idx, col_name in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx, value=str(col_name))
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for row_idx, (_, row) in enumerate(df.iterrows(), start=2):
        for col_idx, col_name in enumerate(headers, start=1):
            val = row[col_name]
            if isinstance(val, pd.Timestamp):
                val = val.strftime("%Y-%m-%d")
            elif pd.isna(val):
                val = ""
            ws.cell(row=row_idx, column=col_idx, value=val)

    for col_idx, col_name in enumerate(headers, start=1):
        max_len = len(str(col_name))
        for row_idx in range(2, len(df) + 2):
            v_str = str(ws.cell(row=row_idx, column=col_idx).value or "")
            if len(v_str) > max_len:
                max_len = len(v_str)
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max_len + 4, 42)
    ws.freeze_panes = "A2"


def export_report(
    result: ForecastResult,
    output_root: Path | None = None,
    run_dir: Path | None = None,
) -> Path:
    """Export 8-sheet Excel workbook and 3 PNG charts into a timestamped run directory."""
    if run_dir is None:
        base_root = output_root if output_root is not None else Path("output")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = base_root / "runs" / stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    chart_paths = render_charts(result, run_dir)

    wb = Workbook()
    ws_dash = wb.active
    ws_dash.title = "0_Dashboard"
    ws_dash["A1"] = f"Weekly Ticket Volume Forecast Dashboard — {result.profile_name}"
    ws_dash["A1"].font = TITLE_FONT
    ws_dash["A2"] = (
        f"Formula: Weekly Forecast = Prophet Clean-Week Baseline × Event Multiplier M "
        f"| Forecast Start: {result.inputs.settings.forecast_start}"
    )
    ws_dash["A2"].font = SUBTITLE_FONT

    # Horizon summary table on Dashboard
    start_row = 4
    if not result.horizons.empty:
        headers = list(result.horizons.columns)
        for c_idx, col_name in enumerate(headers, start=1):
            cell = ws_dash.cell(row=start_row, column=c_idx, value=col_name)
            cell.fill = HEADER_FILL
            cell.font = HEADER_FONT
        for r_offset, (_, row) in enumerate(result.horizons.iterrows(), start=1):
            for c_idx, col_name in enumerate(headers, start=1):
                val = row[col_name]
                if isinstance(val, pd.Timestamp):
                    val = val.strftime("%Y-%m-%d")
                ws_dash.cell(row=start_row + r_offset, column=c_idx, value=val)
        for c_idx in range(1, len(headers) + 1):
            ws_dash.column_dimensions[get_column_letter(c_idx)].width = 20

    # Embed charts onto Dashboard
    chart_anchor_row = start_row + len(result.horizons) + 3
    for key, step_rows in (("overview", 26), ("future", 25), ("backtest", 24)):
        img = XLImage(str(chart_paths[key]))
        img.width = 760
        img.height = 320
        ws_dash.add_image(img, f"A{chart_anchor_row}")
        chart_anchor_row += step_rows

    _write_dataframe_sheet(wb, "1_Weekly_Forecast", result.weekly)
    _write_dataframe_sheet(wb, "2_Horizon_Summary", result.horizons)
    _write_dataframe_sheet(
        wb,
        "3_Recommended_M",
        result.recommended_M,
        empty_message="No historical events found; M defaults to 1.0.",
    )
    _write_dataframe_sheet(
        wb,
        "4_Historical_Events",
        result.occurrences,
        empty_message="No historical event occurrences found.",
    )
    _write_dataframe_sheet(
        wb,
        "5_Future_Events",
        result.resolved_events,
        empty_message="No future events configured.",
    )

    # Sheet 6 combines baseline rolling backtest and 3-way benchmark
    ws_bt = wb.create_sheet("6_Backtest_Benchmark")
    ws_bt["A1"] = "Part A: Clean-Week Rolling Backtest (4-Week Cumulative)"
    ws_bt["A1"].font = TITLE_FONT
    if not result.baseline_backtest.empty:
        bt_cols = list(result.baseline_backtest.columns)
        for c_idx, name in enumerate(bt_cols, start=1):
            c = ws_bt.cell(row=2, column=c_idx, value=name)
            c.fill = HEADER_FILL
            c.font = HEADER_FONT
        for r_idx, (_, row) in enumerate(result.baseline_backtest.iterrows(), start=3):
            for c_idx, name in enumerate(bt_cols, start=1):
                val = row[name]
                if isinstance(val, pd.Timestamp):
                    val = val.strftime("%Y-%m-%d")
                ws_bt.cell(row=r_idx, column=c_idx, value=val)
    bench_row = len(result.baseline_backtest) + 5
    ws_bt.cell(row=bench_row, column=1, value="Part B: Leak-Free 3-Way Model Benchmark (Includes Event Weeks)").font = TITLE_FONT
    if not result.benchmark.empty:
        b_cols = list(result.benchmark.columns)
        for c_idx, name in enumerate(b_cols, start=1):
            c = ws_bt.cell(row=bench_row + 1, column=c_idx, value=name)
            c.fill = HEADER_FILL
            c.font = HEADER_FONT
        for r_idx, (_, row) in enumerate(result.benchmark.iterrows(), start=bench_row + 2):
            for c_idx, name in enumerate(b_cols, start=1):
                ws_bt.cell(row=r_idx, column=c_idx, value=row[name])
    for c_idx in range(1, 12):
        ws_bt.column_dimensions[get_column_letter(c_idx)].width = 18

    warnings_df = pd.DataFrame(
        [
            {"level": w.level, "category": w.category, "message": w.message}
            for w in result.warnings
        ]
    )
    _write_dataframe_sheet(
        wb,
        "7_Validation_Warnings",
        warnings_df,
        empty_message="All input validation checks passed with zero warnings.",
    )

    xlsx_path = run_dir / "weekly_forecast_report.xlsx"
    wb.save(xlsx_path)
    return run_dir
