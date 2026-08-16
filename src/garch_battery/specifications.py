"""The battery of GARCH-family specifications.

Twenty specifications = 5 volatility structures x 4 innovation distributions.
Every specification is built entirely on top of the `arch` package's
``arch.univariate.arch_model`` -- this module only declares *which*
(vol, distribution) combinations belong in the battery, and how to turn one
into a fittable model. No estimation happens here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from arch import arch_model
from arch.univariate.base import ARCHModel

# The five volatility structures in the battery, expressed as the keyword
# arguments `arch_model` needs to build each one. `o=1` is what turns the
# symmetric member of a family into its leverage/asymmetric counterpart.
_VOL_STRUCTURES: dict[str, dict[str, Any]] = {
    "GARCH": {"vol": "GARCH", "p": 1, "o": 0, "q": 1, "power": 2.0},
    "GJR-GARCH": {"vol": "GARCH", "p": 1, "o": 1, "q": 1, "power": 2.0},
    "EGARCH": {"vol": "EGARCH", "p": 1, "o": 1, "q": 1},
    "APARCH": {"vol": "GARCH", "p": 1, "o": 1, "q": 1, "power": 1.0},
    "FIGARCH": {"vol": "FIGARCH", "p": 1, "q": 1},
}

# The four innovation distributions in the battery, in `arch`'s own naming.
_DISTRIBUTIONS: dict[str, str] = {
    "normal": "normal",
    "t": "t",
    "skewt": "skewt",
    "ged": "ged",
}


@dataclass(frozen=True)
class Specification:
    """One (volatility structure, distribution) cell of the battery."""

    name: str
    vol_model: str
    distribution: str
    vol_kwargs: dict[str, Any]

    def build(self, returns, mean: str = "Constant") -> ARCHModel:
        """Construct an (unfitted) ``arch`` model for this specification."""
        return arch_model(
            returns,
            mean=mean,
            dist=self._arch_dist_name(),
            **self.vol_kwargs,
        )

    def _arch_dist_name(self) -> str:
        return _DISTRIBUTIONS[self.distribution]


def default_specifications() -> list[Specification]:
    """The full 5x4 = 20-model battery, in a fixed, deterministic order."""
    specs: list[Specification] = []
    for vol_name, vol_kwargs in _VOL_STRUCTURES.items():
        for dist_name in _DISTRIBUTIONS:
            specs.append(
                Specification(
                    name=f"{vol_name}-{dist_name}",
                    vol_model=vol_name,
                    distribution=dist_name,
                    vol_kwargs=vol_kwargs,
                )
            )
    return specs


#: Convenience lookup: ``SPEC_REGISTRY["GJR-GARCH-t"]`` -> Specification.
SPEC_REGISTRY: dict[str, Specification] = {spec.name: spec for spec in default_specifications()}
