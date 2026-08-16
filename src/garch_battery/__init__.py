"""garch_battery: fit, rank, and stress-test a battery of GARCH-family volatility models."""

from garch_battery.battery import fit_battery
from garch_battery.dcc_garch import fit_dcc
from garch_battery.pipeline import run_battery
from garch_battery.specifications import SPEC_REGISTRY, Specification, default_specifications
from garch_battery.validation import run_monte_carlo_validation

__version__ = "0.2.0"

__all__ = [
    "fit_battery",
    "run_battery",
    "fit_dcc",
    "Specification",
    "default_specifications",
    "SPEC_REGISTRY",
    "run_monte_carlo_validation",
    "__version__",
]
