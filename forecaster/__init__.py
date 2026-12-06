"""White-box weekly ticket volume forecasting package."""

__version__ = "1.0.0"

from forecaster.config import ForecastSettings, ProfileConfig, load_profiles
from forecaster.data_loader import Inputs, ValidationWarning, load_inputs
from forecaster.forecaster import ForecastResult, run_forecast

__all__ = [
    "__version__",
    "ForecastResult",
    "ForecastSettings",
    "Inputs",
    "ProfileConfig",
    "ValidationWarning",
    "load_inputs",
    "load_profiles",
    "run_forecast",
]
