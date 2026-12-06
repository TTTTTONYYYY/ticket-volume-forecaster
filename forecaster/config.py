"""Configuration dataclasses and YAML loader for forecasting profiles."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import yaml

VALID_SEASONALITY_MODES = ("additive", "multiplicative")
VALID_OVERLAP_STRATEGIES = ("multiply", "max", "capped_multiply")


@dataclass
class ForecastSettings:
    """Runtime model hyperparameters and forecast horizon settings."""

    forecast_start: str | None = None
    horizons: List[int] = field(default_factory=lambda: [4, 8, 12])
    yearly_fourier_order: int = 3
    changepoint_prior_scale: float = 0.10
    seasonality_mode: str = "multiplicative"
    m_decay: float = 0.50
    min_clean_weeks: int = 20
    overlap_strategy: str = "capped_multiply"
    max_multiplier: float = 2.50
    interval_width: float = 0.80

    def validate(self) -> None:
        """Validate parameter ranges and invariants."""
        if self.seasonality_mode not in VALID_SEASONALITY_MODES:
            raise ValueError(
                f"Invalid seasonality_mode={self.seasonality_mode!r}; "
                f"must be one of {VALID_SEASONALITY_MODES}"
            )
        if not (0.0 < self.m_decay <= 1.0):
            raise ValueError(f"m_decay must be in (0, 1], got {self.m_decay}")
        if self.overlap_strategy not in VALID_OVERLAP_STRATEGIES:
            raise ValueError(
                f"Invalid overlap_strategy={self.overlap_strategy!r}; "
                f"must be one of {VALID_OVERLAP_STRATEGIES}"
            )
        if self.max_multiplier < 1.0:
            raise ValueError(f"max_multiplier must be >= 1.0, got {self.max_multiplier}")
        if self.yearly_fourier_order < 1:
            raise ValueError(
                f"yearly_fourier_order must be >= 1, got {self.yearly_fourier_order}"
            )
        if self.changepoint_prior_scale <= 0:
            raise ValueError(
                f"changepoint_prior_scale must be > 0, got {self.changepoint_prior_scale}"
            )
        if not self.horizons or any(h <= 0 for h in self.horizons):
            raise ValueError(f"horizons must be positive integers, got {self.horizons}")
        if self.min_clean_weeks < 5:
            raise ValueError(f"min_clean_weeks must be >= 5, got {self.min_clean_weeks}")
        if not (0.0 < self.interval_width < 1.0):
            raise ValueError(
                f"interval_width must be in (0, 1), got {self.interval_width}"
            )


@dataclass
class ProfileConfig:
    """Profile definition for a single business line."""

    name: str
    description: str
    default_input: Path
    output_root: Path
    settings: ForecastSettings


def load_profiles(config_path: str | Path | None = None) -> Dict[str, ProfileConfig]:
    """Load and validate all business-line profiles from YAML."""
    if config_path is None:
        config_path = Path(__file__).resolve().parent.parent / "config" / "profiles.yaml"
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Profile config not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    profiles_raw = raw.get("profiles")
    if not isinstance(profiles_raw, dict) or not profiles_raw:
        raise ValueError(f"No profiles found in {path}")

    base_dir = path.resolve().parent.parent
    profiles: Dict[str, ProfileConfig] = {}

    for name, item in profiles_raw.items():
        if not isinstance(item, dict):
            raise ValueError(f"Profile {name!r} must be a mapping")
        horizons = [int(h) for h in item.get("horizons", [4, 8, 12])]
        settings = ForecastSettings(
            forecast_start=item.get("forecast_start"),
            horizons=horizons,
            yearly_fourier_order=int(item.get("yearly_fourier_order", 3)),
            changepoint_prior_scale=float(item.get("changepoint_prior_scale", 0.10)),
            seasonality_mode=str(item.get("seasonality_mode", "multiplicative")),
            m_decay=float(item.get("m_decay", 0.50)),
            min_clean_weeks=int(item.get("min_clean_weeks", 20)),
            overlap_strategy=str(item.get("overlap_strategy", "capped_multiply")),
            max_multiplier=float(item.get("max_multiplier", 2.50)),
            interval_width=float(item.get("interval_width", 0.80)),
        )
        settings.validate()

        default_input = Path(item.get("default_input", f"data/demo_{name}.xlsx"))
        if not default_input.is_absolute():
            default_input = base_dir / default_input
        output_root = Path(item.get("output_root", f"output/{name}"))
        if not output_root.is_absolute():
            output_root = base_dir / output_root

        profiles[name] = ProfileConfig(
            name=name,
            description=str(item.get("description", "")),
            default_input=default_input,
            output_root=output_root,
            settings=settings,
        )

    return profiles
