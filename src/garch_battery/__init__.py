"""garch_battery: fit, rank, and stress-test a battery of GARCH-family volatility models."""

from garch_battery.battery import fit_battery
from garch_battery.pipeline import run_battery
from garch_battery.specifications import SPEC_REGISTRY, Specification, default_specifications

__version__ = "0.1.0"

__all__ = [
    "fit_battery",
    "run_battery",
    "Specification",
    "default_specifications",
    "SPEC_REGISTRY",
    "__version__",
]
