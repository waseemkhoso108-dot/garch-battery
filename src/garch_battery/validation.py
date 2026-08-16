"""Monte Carlo parameter-recovery validation.

The rest of this package answers "which model fits this data best?" This
module answers a different, more basic question: **when the true model is
known, does the battery's fitting code actually recover the true
parameters?** Simulate many synthetic series from a known GARCH process,
fit the same specification back on each one, and check that the estimates
are unbiased and that bias/dispersion shrink as the sample size grows
(consistency) -- the standard way an estimator's correctness gets verified
in the statistics literature, and a much stronger claim than "the code runs
without an exception."
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from arch.univariate.distribution import GeneralizedError, Normal, SkewStudent, StudentsT
from joblib import Parallel, delayed

from garch_battery.specifications import Specification

_DIST_CLASSES = {"normal": Normal, "t": StudentsT, "skewt": SkewStudent, "ged": GeneralizedError}


@dataclass
class MonteCarloValidationResult:
    spec_name: str
    true_params: dict[str, float]
    sample_sizes: tuple[int, ...]
    n_replications: int
    raw: pd.DataFrame  # columns: sample_size, replication, converged, <one column per param>

    def bias_table(self) -> pd.DataFrame:
        """Mean bias, RMSE, and convergence rate of each parameter at each
        sample size -- the headline table of the study."""
        converged = self.raw[self.raw["converged"]]
        rows = []
        for t in self.sample_sizes:
            sub = converged[converged["sample_size"] == t]
            conv_rate = (self.raw["sample_size"] == t).sum() and len(sub) / (self.raw["sample_size"] == t).sum()
            for param, true_val in self.true_params.items():
                est = sub[param].to_numpy()
                if len(est) == 0:
                    continue
                bias = est.mean() - true_val
                rmse = float(np.sqrt(np.mean((est - true_val) ** 2)))
                rows.append(
                    {
                        "sample_size": t,
                        "param": param,
                        "true_value": true_val,
                        "mean_estimate": float(est.mean()),
                        "bias": float(bias),
                        "rmse": rmse,
                        "n_converged": len(est),
                        "convergence_rate": conv_rate,
                    }
                )
        return pd.DataFrame(rows)

    def summary(self) -> str:
        table = self.bias_table()
        lines = [
            f"Monte Carlo parameter recovery: {self.spec_name}, "
            f"{self.n_replications} replications per sample size {self.sample_sizes}",
            "",
            table.to_string(index=False),
        ]
        return "\n".join(lines)


def _simulate_and_fit(
    spec: Specification, param_names: list[str], param_vector: list[float], T: int, seed: int
) -> dict:
    try:
        sim_model = spec.build(pd.Series(dtype=float), mean="Constant")
        sim_model.distribution = _DIST_CLASSES[spec.distribution](seed=seed)
        sim = sim_model.simulate(param_vector, nobs=T)
        data = pd.Series(sim["data"].to_numpy())

        fit_model = spec.build(data, mean="Constant")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = fit_model.fit(disp="off", show_warning=False)
        converged = bool(getattr(res.optimization_result, "success", True))
        estimates = dict(zip(param_names, res.params.to_numpy(), strict=True))
        return {"converged": converged, **estimates}
    except Exception:
        return {"converged": False, **{p: float("nan") for p in param_names}}


def run_monte_carlo_validation(
    spec: Specification,
    true_params: dict[str, float],
    sample_sizes: tuple[int, ...] = (500, 1000, 2000),
    n_replications: int = 200,
    seed: int = 0,
    n_jobs: int = -1,
) -> MonteCarloValidationResult:
    """Simulate ``n_replications`` series at each size in ``sample_sizes``
    from ``spec`` with parameters ``true_params``, refit ``spec`` on each,
    and summarize how close the estimates land to the truth.

    Parameters
    ----------
    spec:
        The specification to validate (e.g. ``SPEC_REGISTRY["GARCH-normal"]``).
    true_params:
        The data-generating parameters, keyed by `arch`'s own parameter
        names (e.g. ``{"mu": 0.0, "omega": 0.05, "alpha[1]": 0.1, "beta[1]": 0.85}``).
        Must cover every parameter the specification needs, in any order --
        this function looks up the required order internally.
    n_jobs:
        Parallel workers (joblib, process-based). This is where
        parallelism in this package actually pays off: each replication is
        a full simulate-then-fit unit of real work, unlike fitting the 20
        (fast, small) specs of a single battery.
    """
    probe_model = spec.build(pd.Series(dtype=float), mean="Constant")
    param_names = probe_model._all_parameter_names()
    missing = set(param_names) - set(true_params)
    if missing:
        raise ValueError(f"true_params is missing required parameters for {spec.name}: {sorted(missing)}")
    param_vector = [true_params[p] for p in param_names]

    jobs = [(T, b, seed + 1000 * sample_sizes.index(T) + b) for T in sample_sizes for b in range(n_replications)]

    if n_jobs == 1:
        results = [_simulate_and_fit(spec, param_names, param_vector, T, s) for T, b, s in jobs]
    else:
        results = Parallel(n_jobs=n_jobs)(
            delayed(_simulate_and_fit)(spec, param_names, param_vector, T, s) for T, b, s in jobs
        )

    rows = []
    for (T, b, _), res in zip(jobs, results, strict=True):
        rows.append({"sample_size": T, "replication": b, **res})
    raw = pd.DataFrame(rows)

    return MonteCarloValidationResult(
        spec_name=spec.name,
        true_params=true_params,
        sample_sizes=sample_sizes,
        n_replications=n_replications,
        raw=raw,
    )
