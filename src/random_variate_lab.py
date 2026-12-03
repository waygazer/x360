"""Interactive random-variate generation and distribution visualizer."""

from __future__ import annotations

import math
import tkinter as tk
from dataclasses import dataclass
from tkinter import messagebox, ttk
from typing import Any

import matplotlib
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from scipy import linalg, special, stats


BG = "#07111b"
CARD = "#101d29"
EDGE = "#1c3545"
TEXT = "#e5f1f7"
MUTED = "#8198a8"
CYAN = "#55e6c1"
AMBER = "#ffcf70"
RED = "#ff7d82"

METHODS = (
    "Automatic",
    "Inverse transform",
    "Composition (mixture)",
    "Acceptance-rejection",
    "Special transformation",
    "Box-Muller",
    "Marsaglia-Tsang",
)

DISTRIBUTIONS: dict[str, tuple[str, tuple[tuple[str, float], ...]]] = {
    "Normal": ("continuous", (("Mean", 0), ("Std dev", 1))),
    "Uniform": ("continuous", (("Low", 0), ("High", 1))),
    "Exponential": ("continuous", (("Scale", 1),)),
    "Gamma": ("continuous", (("Shape", 2), ("Scale", 1))),
    "Beta": ("continuous", (("Alpha", 2), ("Beta", 2))),
    "Weibull": ("continuous", (("Shape", 2), ("Scale", 1))),
    "Lognormal": ("continuous", (("Mu (log)", 0), ("Sigma (log)", 0.5))),
    "Logistic": ("continuous", (("Location", 0), ("Scale", 1))),
    "Triangular": ("continuous", (("Low", 0), ("Mode", 0.5), ("High", 1))),
    "Chi-square": ("continuous", (("Degrees of freedom", 4),)),
    "Student's t": ("continuous", (("Degrees of freedom", 5),)),
    "F": ("continuous", (("Numerator df", 5), ("Denominator df", 10))),
    "Inverse Gaussian (Wald)": (
        "continuous",
        (("Mean", 1), ("Shape", 2)),
    ),
    "von Mises": (
        "continuous",
        (("Mean direction (radians)", 0), ("Concentration", 2)),
    ),
    "Exponential power (generalized normal)": (
        "continuous",
        (("Shape", 2), ("Location", 0), ("Scale", 1)),
    ),
    "Stable": (
        "continuous",
        (("Alpha", 1.5), ("Beta", 0), ("Location", 0), ("Scale", 1)),
    ),
    "Pearson Type III": (
        "continuous",
        (("Skewness", 1), ("Location", 0), ("Scale", 1)),
    ),
    "Pearson Type I": (
        "continuous",
        (("Alpha", 2), ("Beta", 2), ("Low", 0), ("High", 1)),
    ),
    "Pearson Type II": (
        "continuous",
        (("Shape", 2), ("Location", 0), ("Scale", 1)),
    ),
    "Pearson Type IV": (
        "continuous",
        (("Shape m", 2.5), ("Skew ν", 0.5), ("Location", 0), ("Scale", 1)),
    ),
    "Pearson Type V": (
        "continuous",
        (("Shape", 3), ("Scale", 1), ("Location", 0)),
    ),
    "Pearson Type VI": (
        "continuous",
        (("Alpha", 2), ("Beta", 3), ("Location", 0), ("Scale", 1)),
    ),
    "Cauchy": ("continuous", (("Location", 0), ("Scale", 1))),
    "Dipole": ("continuous", (("A", 0.25), ("B", 0.25))),
    "Kolmogorov-Smirnov statistic": (
        "continuous",
        (("Sample size", 10),),
    ),
    "Burr XII": (
        "continuous",
        (("Shape c", 2), ("Shape d", 3), ("Location", 0), ("Scale", 1)),
    ),
    "Pareto": ("continuous", (("Shape", 3), ("Scale", 1))),
    "Gumbel (extreme value)": (
        "continuous",
        (("Location", 0), ("Scale", 1)),
    ),
    "Generalized gamma": (
        "continuous",
        (("Shape a", 2), ("Shape c", 1), ("Location", 0), ("Scale", 1)),
    ),
    "Bernoulli": ("discrete", (("Probability", 0.35),)),
    "Binomial": ("discrete", (("Trials", 10), ("Probability", 0.35))),
    "Geometric": ("discrete", (("Probability", 0.35),)),
    "Poisson": ("discrete", (("Rate", 4),)),
    "Negative binomial": ("discrete", (("Successes", 5), ("Probability", 0.5))),
    "Discrete uniform": ("discrete", (("Low", 0), ("High", 10))),
    "Ansari-Bradley statistic": (
        "discrete",
        (("First sample size", 5), ("Second sample size", 5)),
    ),
    "Normal mixture": (
        "continuous",
        (("Weight 1", 0.5), ("Mean 1", -2), ("Std dev 1", 0.7),
         ("Mean 2", 2), ("Std dev 2", 0.7)),
    ),
}


class _PearsonTypeIV(stats.rv_continuous):
    def _pdf(self, x: Any, shape: float, skew: float) -> Any:
        log_normalizer = (
            (2 * shape - 2) * math.log(2)
            + 2 * np.real(special.loggamma(shape + 0.5j * skew))
            - math.log(math.pi)
            - special.gammaln(2 * shape - 1)
        )
        return np.exp(
            log_normalizer
            - shape * np.log1p(np.asarray(x) ** 2)
            - skew * np.arctan(x)
        )


_pearson_type_iv = _PearsonTypeIV(
    a=-np.inf, b=np.inf, name="pearson_type_iv", shapes="shape, skew"
)


@dataclass(frozen=True)
class Distribution:
    name: str
    kind: str
    parameters: dict[str, float]
    frozen: Any = None

    @property
    def is_mixture(self) -> bool:
        return self.name == "Normal mixture"

    def pdf(self, x: Any) -> Any:
        if self.is_mixture:
            p = self.parameters
            return (
                p["Weight 1"] * stats.norm.pdf(x, p["Mean 1"], p["Std dev 1"])
                + (1 - p["Weight 1"])
                * stats.norm.pdf(x, p["Mean 2"], p["Std dev 2"])
            )
        if self.name == "Dipole":
            return _dipole_pdf(x, self.parameters["A"], self.parameters["B"])
        return self.frozen.pmf(x) if self.kind == "discrete" else self.frozen.pdf(x)

    def cdf(self, x: Any) -> Any:
        if self.is_mixture:
            p = self.parameters
            return (
                p["Weight 1"] * stats.norm.cdf(x, p["Mean 1"], p["Std dev 1"])
                + (1 - p["Weight 1"])
                * stats.norm.cdf(x, p["Mean 2"], p["Std dev 2"])
            )
        if self.name == "Dipole":
            return _dipole_cdf(x, self.parameters["A"], self.parameters["B"])
        return self.frozen.cdf(x)

    def ppf(self, probability: Any) -> Any:
        if not self.is_mixture:
            if self.name == "Dipole":
                return _dipole_ppf(
                    probability, self.parameters["A"], self.parameters["B"]
                )
            return self.frozen.ppf(probability)
        p = self.parameters
        low = min(p["Mean 1"] - 12 * p["Std dev 1"], p["Mean 2"] - 12 * p["Std dev 2"])
        high = max(p["Mean 1"] + 12 * p["Std dev 1"], p["Mean 2"] + 12 * p["Std dev 2"])
        probabilities = np.asarray(probability, dtype=float)
        step = max(high - low, p["Std dev 1"], p["Std dev 2"])
        while self.cdf(low) > np.min(probabilities):
            low -= step
            step *= 2
        step = max(high - low, p["Std dev 1"], p["Std dev 2"])
        while self.cdf(high) < np.max(probabilities):
            high += step
            step *= 2
        left = np.full(probabilities.shape, low)
        right = np.full(probabilities.shape, high)
        for _ in range(60):
            middle = (left + right) / 2
            below = self.cdf(middle) < probabilities
            left = np.where(below, middle, left)
            right = np.where(below, right, middle)
        result = (left + right) / 2
        return float(result) if result.ndim == 0 else result

    def support(self) -> tuple[float, float]:
        if self.is_mixture or self.name == "Dipole":
            return -math.inf, math.inf
        return self.frozen.support()


def _dipole_pdf(value: Any, a: float, b: float) -> Any:
    value = np.asarray(value, dtype=float)
    finite = np.isfinite(value)
    safe_value = np.where(finite, value, 0.0)
    denominator = 1 + safe_value**2
    density = (
        (1 - a * a - b * b) / denominator
        + 2 * (a + b * safe_value) ** 2 / denominator**2
    ) / math.pi
    result = np.where(finite, density, 0.0)
    return float(result) if result.ndim == 0 else result


def _dipole_cdf(value: Any, a: float, b: float) -> Any:
    value = np.asarray(value, dtype=float)
    finite = np.isfinite(value)
    safe_value = np.where(finite, value, 0.0)
    rational = (
        (a * a - b * b) * safe_value - 2 * a * b
    ) / (math.pi * (1 + safe_value**2))
    result = 0.5 + np.arctan(value) / math.pi + np.where(finite, rational, 0.0)
    return float(result) if result.ndim == 0 else result


def _dipole_ppf(probability: Any, a: float, b: float) -> Any:
    probability = np.asarray(probability, dtype=float)
    flat = probability.ravel()
    result = np.full(flat.shape, np.nan)
    result[flat == 0] = -math.inf
    result[flat == 1] = math.inf
    valid = (flat > 0) & (flat < 1)
    targets = flat[valid]
    if targets.size:
        left = np.full(targets.shape, -1.0)
        right = np.full(targets.shape, 1.0)
        for _ in range(1024):
            expand_left = _dipole_cdf(left, a, b) > targets
            expand_right = _dipole_cdf(right, a, b) < targets
            if not np.any(expand_left) and not np.any(expand_right):
                break
            left[expand_left] *= 2
            right[expand_right] *= 2
        else:
            raise ValueError("Could not bracket the dipole quantile.")
        for _ in range(80):
            middle = (left + right) / 2
            below = _dipole_cdf(middle, a, b) < targets
            left = np.where(below, middle, left)
            right = np.where(below, right, middle)
        result[valid] = (left + right) / 2
    result = result.reshape(probability.shape)
    return float(result) if result.ndim == 0 else result


def build_distribution(name: str, values: dict[str, float]) -> Distribution:
    if name not in DISTRIBUTIONS:
        raise ValueError(f"Unknown distribution: {name}")
    kind = DISTRIBUTIONS[name][0]
    expected_parameters = {key for key, _ in DISTRIBUTIONS[name][1]}
    if set(values) != expected_parameters:
        expected = ", ".join(key for key, _ in DISTRIBUTIONS[name][1])
        raise ValueError(f"{name} requires exactly these parameters: {expected}.")
    p = {key: float(value) for key, value in values.items()}
    if any(not math.isfinite(value) for value in p.values()):
        raise ValueError("Distribution parameters must be finite numbers.")

    def positive(*keys: str) -> None:
        for key in keys:
            if p[key] <= 0:
                raise ValueError(f"{key} must be greater than zero.")

    frozen = None
    if name == "Normal":
        positive("Std dev")
        frozen = stats.norm(loc=p["Mean"], scale=p["Std dev"])
    elif name == "Uniform":
        if p["High"] <= p["Low"]:
            raise ValueError("High must be greater than Low.")
        frozen = stats.uniform(loc=p["Low"], scale=p["High"] - p["Low"])
    elif name == "Exponential":
        positive("Scale")
        frozen = stats.expon(scale=p["Scale"])
    elif name == "Gamma":
        positive("Shape", "Scale")
        frozen = stats.gamma(a=p["Shape"], scale=p["Scale"])
    elif name == "Beta":
        positive("Alpha", "Beta")
        frozen = stats.beta(a=p["Alpha"], b=p["Beta"])
    elif name == "Pearson Type I":
        positive("Alpha", "Beta")
        if p["High"] <= p["Low"]:
            raise ValueError("High must be greater than Low.")
        frozen = stats.beta(
            a=p["Alpha"],
            b=p["Beta"],
            loc=p["Low"],
            scale=p["High"] - p["Low"],
        )
    elif name == "Pearson Type II":
        positive("Shape", "Scale")
        frozen = stats.beta(
            a=p["Shape"],
            b=p["Shape"],
            loc=p["Location"] - p["Scale"],
            scale=2 * p["Scale"],
        )
    elif name == "Weibull":
        positive("Shape", "Scale")
        frozen = stats.weibull_min(c=p["Shape"], scale=p["Scale"])
    elif name == "Lognormal":
        positive("Sigma (log)")
        frozen = stats.lognorm(s=p["Sigma (log)"], scale=math.exp(p["Mu (log)"]))
    elif name == "Logistic":
        positive("Scale")
        frozen = stats.logistic(loc=p["Location"], scale=p["Scale"])
    elif name == "Triangular":
        if not p["Low"] <= p["Mode"] <= p["High"] or p["High"] <= p["Low"]:
            raise ValueError("Triangular parameters must satisfy Low ≤ Mode ≤ High.")
        frozen = stats.triang(
            c=(p["Mode"] - p["Low"]) / (p["High"] - p["Low"]),
            loc=p["Low"],
            scale=p["High"] - p["Low"],
        )
    elif name == "Chi-square":
        positive("Degrees of freedom")
        frozen = stats.chi2(df=p["Degrees of freedom"])
    elif name == "Student's t":
        positive("Degrees of freedom")
        frozen = stats.t(df=p["Degrees of freedom"])
    elif name == "F":
        positive("Numerator df", "Denominator df")
        frozen = stats.f(dfn=p["Numerator df"], dfd=p["Denominator df"])
    elif name == "Inverse Gaussian (Wald)":
        positive("Mean", "Shape")
        frozen = stats.invgauss(
            mu=p["Mean"] / p["Shape"], scale=p["Shape"]
        )
    elif name == "von Mises":
        if p["Concentration"] < 0:
            raise ValueError("Concentration must be zero or greater.")
        frozen = stats.vonmises_line(
            p["Concentration"], loc=p["Mean direction (radians)"]
        )
    elif name == "Exponential power (generalized normal)":
        positive("Shape", "Scale")
        frozen = stats.gennorm(
            beta=p["Shape"], loc=p["Location"], scale=p["Scale"]
        )
    elif name == "Stable":
        if not 0 < p["Alpha"] <= 2:
            raise ValueError("Stable Alpha must satisfy 0 < Alpha ≤ 2.")
        if not -1 <= p["Beta"] <= 1:
            raise ValueError("Stable Beta must satisfy −1 ≤ Beta ≤ 1.")
        positive("Scale")
        frozen = stats.levy_stable(
            alpha=p["Alpha"],
            beta=p["Beta"],
            loc=p["Location"],
            scale=p["Scale"],
        )
    elif name == "Pearson Type III":
        positive("Scale")
        frozen = stats.pearson3(
            skew=p["Skewness"], loc=p["Location"], scale=p["Scale"]
        )
    elif name == "Pearson Type IV":
        positive("Shape m", "Scale")
        if p["Shape m"] <= 0.5:
            raise ValueError("Pearson Type IV Shape m must be greater than 0.5.")
        frozen = _pearson_type_iv(
            p["Shape m"],
            p["Skew ν"],
            loc=p["Location"],
            scale=p["Scale"],
        )
    elif name == "Pearson Type V":
        positive("Shape", "Scale")
        frozen = stats.invgamma(
            a=p["Shape"], loc=p["Location"], scale=p["Scale"]
        )
    elif name == "Pearson Type VI":
        positive("Alpha", "Beta", "Scale")
        frozen = stats.betaprime(
            a=p["Alpha"],
            b=p["Beta"],
            loc=p["Location"],
            scale=p["Scale"],
        )
    elif name == "Cauchy":
        positive("Scale")
        frozen = stats.cauchy(loc=p["Location"], scale=p["Scale"])
    elif name == "Dipole":
        if p["A"] ** 2 + p["B"] ** 2 > 1:
            raise ValueError("Dipole parameters must satisfy A² + B² ≤ 1.")
    elif name == "Kolmogorov-Smirnov statistic":
        _integer(p["Sample size"], "Sample size", minimum=1)
        frozen = stats.kstwo(int(p["Sample size"]))
    elif name == "Burr XII":
        positive("Shape c", "Shape d", "Scale")
        frozen = stats.burr12(
            c=p["Shape c"],
            d=p["Shape d"],
            loc=p["Location"],
            scale=p["Scale"],
        )
    elif name == "Pareto":
        positive("Shape", "Scale")
        frozen = stats.pareto(b=p["Shape"], scale=p["Scale"])
    elif name == "Gumbel (extreme value)":
        positive("Scale")
        frozen = stats.gumbel_r(loc=p["Location"], scale=p["Scale"])
    elif name == "Generalized gamma":
        positive("Shape a", "Shape c", "Scale")
        frozen = stats.gengamma(
            a=p["Shape a"],
            c=p["Shape c"],
            loc=p["Location"],
            scale=p["Scale"],
        )
    elif name == "Bernoulli":
        _probability(p["Probability"])
        frozen = stats.bernoulli(p=p["Probability"])
    elif name == "Binomial":
        _integer(p["Trials"], "Trials", minimum=0)
        _probability(p["Probability"])
        frozen = stats.binom(n=int(p["Trials"]), p=p["Probability"])
    elif name == "Geometric":
        _probability(p["Probability"], exclusive_zero=True)
        frozen = stats.geom(p=p["Probability"])
    elif name == "Poisson":
        if p["Rate"] < 0:
            raise ValueError("Rate must be zero or greater.")
        frozen = stats.poisson(mu=p["Rate"])
    elif name == "Negative binomial":
        _integer(p["Successes"], "Successes", minimum=1)
        _probability(p["Probability"], exclusive_zero=True)
        frozen = stats.nbinom(n=int(p["Successes"]), p=p["Probability"])
    elif name == "Discrete uniform":
        low = _integer(p["Low"], "Low")
        high = _integer(p["High"], "High")
        if high < low:
            raise ValueError("High must be greater than or equal to Low.")
        frozen = stats.randint(low=low, high=high + 1)
    elif name == "Ansari-Bradley statistic":
        first_size = _integer(p["First sample size"], "First sample size", minimum=1)
        second_size = _integer(p["Second sample size"], "Second sample size", minimum=1)
        frozen = _ansari_bradley_distribution(first_size, second_size)
    elif name == "Normal mixture":
        _probability(p["Weight 1"])
        positive("Std dev 1", "Std dev 2")
    return Distribution(name, kind, dict(p), frozen)


def _ansari_bradley_distribution(first_size: int, second_size: int) -> Any:
    total_size = first_size + second_size
    if total_size > 40:
        raise ValueError("The exact Ansari-Bradley distribution is limited to 40 observations.")
    scores = [min(rank, total_size + 1 - rank) for rank in range(1, total_size + 1)]
    ways: list[dict[int, int]] = [dict() for _ in range(first_size + 1)]
    ways[0][0] = 1
    for processed, score in enumerate(scores):
        for selected in range(min(processed, first_size - 1), -1, -1):
            for subtotal, count in tuple(ways[selected].items()):
                destination = ways[selected + 1]
                destination[subtotal + score] = (
                    destination.get(subtotal + score, 0) + count
                )
    counts = ways[first_size]
    support = np.asarray(sorted(counts), dtype=np.int64)
    probabilities = np.asarray(
        [counts[int(value)] / math.comb(total_size, first_size) for value in support],
        dtype=float,
    )
    return stats.rv_discrete(
        name="ansari_bradley", values=(support, probabilities)
    )


def _probability(value: float, exclusive_zero: bool = False) -> None:
    if value > 1 or value < 0 or (exclusive_zero and value == 0):
        bounds = "0 < p ≤ 1" if exclusive_zero else "0 ≤ p ≤ 1"
        raise ValueError(f"Probability must satisfy {bounds}.")


def _integer(value: float, label: str, minimum: int | None = None) -> int:
    if not float(value).is_integer() or (minimum is not None and value < minimum):
        constraint = f"an integer ≥ {minimum}" if minimum is not None else "an integer"
        raise ValueError(f"{label} must be {constraint}.")
    return int(value)


def _marsaglia_tsang_gamma(
    rng: np.random.Generator, shape: float, scale: float, size: int
) -> np.ndarray:
    if shape < 1:
        return _marsaglia_tsang_gamma(rng, shape + 1, scale, size) * (
            rng.random(size) ** (1 / shape)
        )
    d = shape - 1 / 3
    c = 1 / math.sqrt(9 * d)
    result = np.empty(size)
    remaining = np.arange(size)
    while remaining.size:
        normal = rng.standard_normal(remaining.size)
        v_base = 1 + c * normal
        valid = v_base > 0
        v = v_base[valid] ** 3
        x = normal[valid]
        u = rng.random(remaining.size)[valid]
        accept = (u < 1 - 0.0331 * x**4) | (
            np.log(u) < 0.5 * x**2 + d * (1 - v + np.log(v))
        )
        accepted_indices = remaining[valid][accept]
        result[accepted_indices] = d * v[accept] * scale
        remaining = np.delete(remaining, np.flatnonzero(valid)[accept])
    return result


def _rejection_envelope(distribution: Distribution) -> float:
    low, high = distribution.support()
    if distribution.name == "Uniform":
        maximum_density = 1 / (high - low)
    elif distribution.name == "Triangular":
        maximum_density = 2 / (high - low)
    elif distribution.name == "Beta":
        alpha = distribution.parameters["Alpha"]
        beta = distribution.parameters["Beta"]
        candidates = [low, high]
        if alpha > 1 and beta > 1:
            candidates.append((alpha - 1) / (alpha + beta - 2))
        maximum_density = float(np.max(distribution.pdf(np.asarray(candidates))))
    else:
        raise ValueError("No exact rejection envelope is implemented for this distribution.")
    return maximum_density * (1 + 1e-12)


def _accept_reject(
    distribution: Distribution, rng: np.random.Generator, size: int
) -> np.ndarray:
    low, high = distribution.support()
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError("Acceptance-rejection is available for bounded distributions only.")
    if distribution.kind == "discrete":
        low_i, high_i = math.ceil(low), math.floor(high)
        if high_i - low_i > 10000:
            raise ValueError("The discrete support is too large for this rejection sampler.")
        support = np.arange(low_i, high_i + 1)
        probabilities = np.asarray(distribution.pdf(support), dtype=float)
        envelope = float(probabilities.max())
        accepted: list[np.ndarray] = []
        count = 0
        while count < size:
            candidates = rng.integers(low_i, high_i + 1, size=max(128, 2 * (size - count)))
            keep = rng.random(candidates.size) < distribution.pdf(candidates) / envelope
            accepted.append(candidates[keep])
            count += int(keep.sum())
        return np.concatenate(accepted)[:size]

    if distribution.name == "Beta" and (
        distribution.parameters["Alpha"] < 1 or distribution.parameters["Beta"] < 1
    ):
        raise ValueError("Acceptance-rejection needs Beta shapes of at least 1.")
    envelope = _rejection_envelope(distribution)
    if not math.isfinite(envelope) or envelope <= 0:
        raise ValueError("Could not construct a finite rejection envelope.")
    accepted_values: list[np.ndarray] = []
    count = 0
    while count < size:
        candidates = rng.uniform(low, high, size=max(128, 2 * (size - count)))
        densities = np.asarray(distribution.pdf(candidates), dtype=float)
        if np.any(densities > envelope):
            raise ValueError("The rejection envelope was exceeded; use inverse transform.")
        keep = rng.random(candidates.size) * envelope < densities
        accepted_values.append(candidates[keep])
        count += int(keep.sum())
    return np.concatenate(accepted_values)[:size]


def _sample_pearson_type_iv(
    rng: np.random.Generator, parameters: dict[str, float], size: int
) -> np.ndarray:
    shape, skew = parameters["Shape m"], parameters["Skew ν"]
    accepted_values: list[np.ndarray] = []
    accepted_count = 0
    attempts = 0
    max_attempts = max(10_000, size * 100)
    while accepted_count < size and attempts < max_attempts:
        remaining = size - accepted_count
        proposal_count = min(max(256, 2 * remaining), max_attempts - attempts)
        theta = np.arcsin(2 * rng.beta(shape - 0.5, shape - 0.5, proposal_count) - 1)
        acceptance_probability = np.exp(
            np.minimum(-skew * theta - abs(skew) * math.pi / 2, 0)
        )
        keep = rng.random(proposal_count) < acceptance_probability
        accepted = theta[keep]
        if accepted.size:
            accepted_values.append(accepted)
            accepted_count += accepted.size
        attempts += proposal_count
    if accepted_count < size:
        raise ValueError(
            "Pearson Type IV rejection sampling exceeded its attempt limit; "
            "reduce |Skew ν| or use inverse transform."
        )
    theta_samples = np.concatenate(accepted_values)[:size]
    return parameters["Location"] + parameters["Scale"] * np.tan(theta_samples)


def _sample_dipole(
    rng: np.random.Generator, parameters: dict[str, float], size: int
) -> np.ndarray:
    angle = rng.uniform(0, 2 * math.pi, size)
    radius = np.sqrt(rng.random(size))
    x = radius * np.cos(angle)
    y = radius * np.sin(angle)
    denominator = x + parameters["A"]
    return (y + parameters["B"]) / denominator


def sample_variates(
    distribution: Distribution, method: str, size: int, seed: int
) -> tuple[np.ndarray, str]:
    if size < 1 or size > 200_000:
        raise ValueError("Sample size must be between 1 and 200,000.")
    rng = np.random.default_rng(seed)
    selected = method
    if selected == "Automatic":
        if distribution.is_mixture:
            selected = "Composition (mixture)"
        elif distribution.name == "Normal":
            selected = "Box-Muller"
        elif distribution.name in {"Gamma", "Chi-square"}:
            selected = "Marsaglia-Tsang"
        elif distribution.name in {
            "Inverse Gaussian (Wald)",
            "von Mises",
            "Exponential power (generalized normal)",
            "Stable",
            "Cauchy",
            "Pearson Type IV",
            "Dipole",
        }:
            selected = "Special transformation"
        else:
            selected = "Inverse transform"
    if selected == "Special transformation":
        if distribution.name == "Normal":
            selected = "Box-Muller"
        elif distribution.name in {"Gamma", "Chi-square"}:
            selected = "Marsaglia-Tsang"
        elif distribution.name not in {
            "Inverse Gaussian (Wald)",
            "von Mises",
            "Exponential power (generalized normal)",
            "Stable",
            "Cauchy",
            "Pearson Type IV",
            "Dipole",
        }:
            raise ValueError(
                "Special transformations are unavailable for this distribution."
            )

    if selected == "Inverse transform":
        uniforms = np.clip(rng.random(size), np.finfo(float).tiny, 1 - np.finfo(float).eps)
        samples = distribution.ppf(uniforms)
    elif selected == "Composition (mixture)":
        if not distribution.is_mixture:
            raise ValueError("Composition sampling is provided for Normal mixture.")
        p = distribution.parameters
        choose_first = rng.random(size) < p["Weight 1"]
        samples = np.empty(size)
        first_count = int(choose_first.sum())
        samples[choose_first] = rng.normal(p["Mean 1"], p["Std dev 1"], first_count)
        samples[~choose_first] = rng.normal(
            p["Mean 2"], p["Std dev 2"], size - first_count
        )
    elif selected == "Acceptance-rejection":
        samples = _accept_reject(distribution, rng, size)
    elif selected == "Box-Muller":
        if distribution.name != "Normal":
            raise ValueError("Box-Muller is available for the Normal distribution.")
        p = distribution.parameters
        pairs = (size + 1) // 2
        u1 = np.maximum(rng.random(pairs), np.finfo(float).tiny)
        u2 = rng.random(pairs)
        radius = np.sqrt(-2 * np.log(u1))
        angles = 2 * np.pi * u2
        standard = np.column_stack((radius * np.cos(angles), radius * np.sin(angles))).ravel()
        samples = p["Mean"] + p["Std dev"] * standard[:size]
    elif selected == "Marsaglia-Tsang":
        if distribution.name == "Gamma":
            p = distribution.parameters
            samples = _marsaglia_tsang_gamma(rng, p["Shape"], p["Scale"], size)
        elif distribution.name == "Chi-square":
            samples = _marsaglia_tsang_gamma(
                rng, distribution.parameters["Degrees of freedom"] / 2, 2, size
            )
        else:
            raise ValueError("Marsaglia-Tsang is available for Gamma and Chi-square.")
    elif selected == "Special transformation":
        p = distribution.parameters
        if distribution.name == "Inverse Gaussian (Wald)":
            mean, shape = p["Mean"], p["Shape"]
            normal_squared = rng.standard_normal(size) ** 2
            ratio = mean * normal_squared / (2 * shape)
            candidate = mean / (
                1 + ratio + np.hypot(ratio, np.sqrt(2 * ratio))
            )
            choose_candidate = rng.random(size) <= mean / (mean + candidate)
            samples = np.where(choose_candidate, candidate, mean**2 / candidate)
        elif distribution.name == "Exponential power (generalized normal)":
            gamma = rng.gamma(shape=1 / p["Shape"], size=size)
            signs = 2 * rng.integers(0, 2, size=size) - 1
            samples = (
                p["Location"]
                + p["Scale"] * signs * gamma ** (1 / p["Shape"])
            )
        elif distribution.name == "Cauchy":
            uniforms = np.clip(
                rng.random(size), np.finfo(float).eps, 1 - np.finfo(float).eps
            )
            samples = p["Location"] + p["Scale"] * np.tan(np.pi * (uniforms - 0.5))
        elif distribution.name in {"von Mises", "Stable"}:
            samples = distribution.frozen.rvs(size=size, random_state=rng)
        elif distribution.name == "Pearson Type IV":
            samples = _sample_pearson_type_iv(rng, p, size)
        elif distribution.name == "Dipole":
            samples = _sample_dipole(rng, p, size)
        else:
            raise ValueError(f"Special transformations are not available for {distribution.name}.")
    else:
        raise ValueError(f"Unknown generation method: {selected}")
    return np.asarray(samples), selected


def _validate_sample_size(size: int) -> None:
    if size < 1 or size > 200_000:
        raise ValueError("Sample size must be between 1 and 200,000.")


def _whole_number(value: float, label: str) -> int:
    if not math.isfinite(float(value)) or not float(value).is_integer():
        raise ValueError(f"{label} must be a whole number.")
    return int(value)


def _cholesky_factor(matrix: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 2:
        raise ValueError(f"{name} must be a square matrix of dimension at least 2.")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} values must be finite.")
    if not np.allclose(matrix, matrix.T):
        raise ValueError(f"{name} must be symmetric.")
    try:
        return matrix, np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as error:
        raise ValueError(f"{name} must be positive definite.") from error


def sample_multivariate_normal(
    mean: np.ndarray, covariance: np.ndarray, size: int, seed: int
) -> tuple[np.ndarray, str]:
    _validate_sample_size(size)
    mean = np.asarray(mean, dtype=float)
    if mean.ndim != 1 or mean.size < 2:
        raise ValueError("The multivariate normal mean must have at least two values.")
    if not np.isfinite(mean).all():
        raise ValueError("Means and covariance values must be finite.")
    covariance, transform = _cholesky_factor(covariance, "The covariance matrix")
    if covariance.shape != (mean.size, mean.size):
        raise ValueError("Mean vector and covariance matrix dimensions must match.")
    rng = np.random.default_rng(seed)
    standard_samples = rng.standard_normal((size, mean.size))
    return standard_samples @ transform.T + mean, "Cholesky transformation"


def sample_bivariate_normal(
    mean: np.ndarray, covariance: np.ndarray, size: int, seed: int
) -> tuple[np.ndarray, str]:
    return sample_multivariate_normal(mean, covariance, size, seed)


def sample_multivariate_student_t(
    mean: np.ndarray, scale: np.ndarray, degrees_freedom: float, size: int, seed: int
) -> tuple[np.ndarray, str]:
    _validate_sample_size(size)
    mean = np.asarray(mean, dtype=float)
    if mean.ndim != 1 or mean.size < 2 or not np.isfinite(mean).all():
        raise ValueError("The multivariate t location must have at least two finite values.")
    if not math.isfinite(degrees_freedom) or degrees_freedom <= 0:
        raise ValueError("Degrees of freedom must be finite and greater than zero.")
    scale, transform = _cholesky_factor(scale, "The scale matrix")
    if scale.shape != (mean.size, mean.size):
        raise ValueError("Location vector and scale matrix dimensions must match.")
    rng = np.random.default_rng(seed)
    normal = rng.standard_normal((size, mean.size)) @ transform.T
    chi_square = rng.chisquare(degrees_freedom, size=size)
    if np.any(chi_square <= 0) or not np.isfinite(chi_square).all():
        raise ValueError("The Student t scale mixture was numerically unstable.")
    samples = mean + normal / np.sqrt(chi_square / degrees_freedom)[:, None]
    if not np.isfinite(samples).all():
        raise ValueError("The Student t sample exceeded the numeric range.")
    return samples, "Normal–chi-square scale mixture"


def sample_multivariate_ar1(
    transition: np.ndarray,
    innovation_covariance: np.ndarray,
    size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, str]:
    _validate_sample_size(size)
    transition = np.asarray(transition, dtype=float)
    if (
        transition.ndim != 2
        or transition.shape[0] != transition.shape[1]
        or not 2 <= transition.shape[0] <= 6
        or not np.isfinite(transition).all()
    ):
        raise ValueError("The AR(1) transition matrix must be finite and 2–6 dimensional.")
    dimension = transition.shape[0]
    innovation_covariance, innovation_factor = _cholesky_factor(
        innovation_covariance, "The innovation covariance matrix"
    )
    if innovation_covariance.shape != (dimension, dimension):
        raise ValueError("Transition and innovation covariance dimensions must match.")
    spectral_radius = float(np.max(np.abs(np.linalg.eigvals(transition))))
    if not math.isfinite(spectral_radius) or spectral_radius >= 1:
        raise ValueError("The AR(1) transition matrix must have spectral radius below 1.")
    try:
        stationary_covariance = linalg.solve_discrete_lyapunov(
            transition, innovation_covariance
        )
    except (ValueError, np.linalg.LinAlgError) as error:
        raise ValueError("Could not solve the AR(1) stationary covariance equation.") from error
    stationary_covariance = (stationary_covariance + stationary_covariance.T) / 2
    _, stationary_factor = _cholesky_factor(
        stationary_covariance, "The AR(1) stationary covariance matrix"
    )
    rng = np.random.default_rng(seed)
    samples = np.empty((size, dimension), dtype=float)
    samples[0] = rng.standard_normal(dimension) @ stationary_factor.T
    innovations = rng.standard_normal((max(0, size - 1), dimension)) @ innovation_factor.T
    for index in range(1, size):
        samples[index] = transition @ samples[index - 1] + innovations[index - 1]
    if not np.isfinite(samples).all():
        raise ValueError("The AR(1) time series exceeded the numeric range.")
    return samples, stationary_covariance, "Stationary initialization and AR(1) recursion"


def sample_wishart(
    scale: np.ndarray, degrees_freedom: float, size: int, seed: int
) -> tuple[np.ndarray, str]:
    _validate_sample_size(size)
    scale, factor = _cholesky_factor(scale, "The Wishart scale matrix")
    dimension = scale.shape[0]
    if not math.isfinite(degrees_freedom) or degrees_freedom <= dimension - 1:
        raise ValueError(
            f"Wishart degrees of freedom must be greater than {dimension - 1}."
        )
    rng = np.random.default_rng(seed)
    bartlett = np.zeros((size, dimension, dimension), dtype=float)
    for row in range(dimension):
        bartlett[:, row, row] = np.sqrt(
            rng.chisquare(degrees_freedom - row, size=size)
        )
        if row:
            bartlett[:, row, :row] = rng.standard_normal((size, row))
    standard_wishart = bartlett @ np.swapaxes(bartlett, 1, 2)
    samples = factor @ standard_wishart @ factor.T
    if not np.isfinite(samples).all():
        raise ValueError("The Wishart sample exceeded the numeric range.")
    return samples, "Bartlett decomposition"


def _validate_correlation_matrix(matrix: np.ndarray, label: str) -> tuple[np.ndarray, np.ndarray]:
    matrix, factor = _cholesky_factor(matrix, label)
    if not np.allclose(np.diag(matrix), 1.0, rtol=0.0, atol=1e-10):
        raise ValueError(f"{label} must have ones on the diagonal.")
    return matrix, factor


def sample_gaussian_copula(
    correlation: np.ndarray,
    size: int,
    seed: int,
    marginal: str,
    first_parameter: np.ndarray | None = None,
    second_parameter: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    _validate_sample_size(size)
    correlation, factor = _validate_correlation_matrix(
        correlation, "The latent correlation matrix"
    )
    dimension = correlation.shape[0]
    if marginal not in {"uniform", "gamma", "beta"}:
        raise ValueError(f"Unknown Gaussian-copula marginal: {marginal}")
    if marginal != "uniform":
        if first_parameter is None:
            raise ValueError(f"{marginal.title()} marginal parameters are required.")
        first_parameter = np.asarray(first_parameter, dtype=float)
        if first_parameter.shape != (dimension,) or not np.isfinite(first_parameter).all():
            raise ValueError(f"{marginal.title()} parameters must match the dimension.")
        if np.any(first_parameter <= 0):
            raise ValueError(f"{marginal.title()} parameters must be greater than zero.")
    if marginal == "gamma":
        if second_parameter is None:
            raise ValueError("Gamma scale parameters are required.")
        second_parameter = np.asarray(second_parameter, dtype=float)
        if second_parameter.shape != (dimension,) or not np.isfinite(second_parameter).all():
            raise ValueError("Gamma scales must match the dimension and be finite.")
        if np.any(second_parameter <= 0):
            raise ValueError("Gamma scales must be greater than zero.")
    elif marginal == "beta":
        if second_parameter is None:
            raise ValueError("Beta parameters are required.")
        second_parameter = np.asarray(second_parameter, dtype=float)
        if second_parameter.shape != (dimension,) or not np.isfinite(second_parameter).all():
            raise ValueError("Beta parameters must match the dimension and be finite.")
        if np.any(second_parameter <= 0):
            raise ValueError("Beta parameters must be greater than zero.")

    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((size, dimension)) @ factor.T
    uniforms = np.clip(
        stats.norm.cdf(latent), np.finfo(float).tiny, 1 - np.finfo(float).eps
    )
    if marginal == "uniform":
        samples = uniforms
    elif marginal == "gamma":
        samples = stats.gamma.ppf(uniforms, a=first_parameter, scale=second_parameter)
    else:
        samples = stats.beta.ppf(uniforms, a=first_parameter, b=second_parameter)
    if not np.isfinite(samples).all():
        raise ValueError("The Gaussian-copula sample exceeded the numeric range.")
    return samples, "Gaussian copula (latent normal transformation)"


def sample_noncentral_wishart(
    scale: np.ndarray,
    noncentrality: np.ndarray,
    degrees_freedom: float,
    size: int,
    seed: int,
) -> tuple[np.ndarray, str]:
    _validate_sample_size(size)
    scale, factor = _cholesky_factor(scale, "The Wishart scale matrix")
    dimension = scale.shape[0]
    degrees_freedom = _whole_number(degrees_freedom, "Degrees of freedom")
    if degrees_freedom < dimension:
        raise ValueError(
            f"Noncentral Wishart degrees of freedom must be at least {dimension}."
        )
    noncentrality = np.asarray(noncentrality, dtype=float)
    if noncentrality.shape != (dimension, dimension) or not np.isfinite(noncentrality).all():
        raise ValueError("The noncentrality matrix must be finite and match the dimension.")
    if not np.allclose(noncentrality, noncentrality.T):
        raise ValueError("The noncentrality matrix must be symmetric.")
    eigenvalues, eigenvectors = np.linalg.eigh(noncentrality)
    tolerance = 1e-10 * max(1.0, float(np.max(np.abs(eigenvalues))))
    if np.min(eigenvalues) < -tolerance:
        raise ValueError("The noncentrality matrix must be positive semidefinite.")
    mean_factor = np.sqrt(np.maximum(eigenvalues, 0))[:, None] * eigenvectors.T

    rng = np.random.default_rng(seed)
    samples = np.zeros((size, dimension, dimension), dtype=float)
    for row in range(degrees_freedom):
        observations = rng.standard_normal((size, dimension)) @ factor.T
        if row < dimension:
            observations += mean_factor[row]
        samples += np.einsum("ni,nj->nij", observations, observations)
    if not np.isfinite(samples).all():
        raise ValueError("The noncentral Wishart sample exceeded the numeric range.")
    return samples, "Noncentral Wishart normal-matrix construction"


def sample_random_correlation_matrices(
    dimension: int, degrees_freedom: float, size: int, seed: int
) -> tuple[np.ndarray, str]:
    samples, _ = sample_wishart(np.eye(dimension), degrees_freedom, size, seed)
    standard_deviations = np.sqrt(
        np.diagonal(samples, axis1=1, axis2=2)
    )
    if not np.isfinite(standard_deviations).all() or np.any(standard_deviations <= 0):
        raise ValueError("The random correlation matrix was numerically singular.")
    correlations = samples / standard_deviations[:, :, None]
    correlations /= standard_deviations[:, None, :]
    return correlations, "Wishart-normalized correlation matrix generation"


def sample_covariance_matrices(
    covariance: np.ndarray, observations: float, size: int, seed: int
) -> tuple[np.ndarray, str]:
    covariance, _ = _cholesky_factor(covariance, "The population covariance matrix")
    observations = _whole_number(observations, "Sample size")
    dimension = covariance.shape[0]
    if observations <= dimension:
        raise ValueError(f"Sample size must be greater than the dimension ({dimension}).")
    samples, _ = sample_wishart(covariance, observations - 1, size, seed)
    return samples / (observations - 1), "Wishart sample-covariance construction"


def sample_bivariate_discrete(
    joint_probabilities: np.ndarray, size: int, seed: int
) -> tuple[np.ndarray, np.ndarray, str]:
    _validate_sample_size(size)
    joint_probabilities = np.asarray(joint_probabilities, dtype=float)
    if (
        joint_probabilities.ndim != 2
        or not 2 <= joint_probabilities.shape[0] <= 6
        or not 2 <= joint_probabilities.shape[1] <= 6
    ):
        raise ValueError("The joint PMF must have 2–6 categories on each axis.")
    if not np.isfinite(joint_probabilities).all() or np.any(joint_probabilities < 0):
        raise ValueError("Joint probabilities must be finite and non-negative.")
    if not np.isclose(np.sum(joint_probabilities), 1.0, rtol=0.0, atol=1e-10):
        raise ValueError("Joint probabilities must sum to 1.")
    rng = np.random.default_rng(seed)
    flat_indices = rng.choice(
        joint_probabilities.size, size=size, p=joint_probabilities.ravel()
    )
    samples = np.column_stack(np.unravel_index(flat_indices, joint_probabilities.shape))
    row_values = np.arange(joint_probabilities.shape[0])
    column_values = np.arange(joint_probabilities.shape[1])
    theoretical_mean = np.asarray(
        [
            np.sum(joint_probabilities, axis=1) @ row_values,
            np.sum(joint_probabilities, axis=0) @ column_values,
        ]
    )
    return samples, theoretical_mean, "Joint-PMF categorical sampling"


def sample_contingency_tables(
    row_margins: np.ndarray, column_margins: np.ndarray, size: int, seed: int
) -> tuple[np.ndarray, str]:
    _validate_sample_size(size)

    def validate_margins(margins: np.ndarray, label: str) -> np.ndarray:
        margins = np.asarray(margins, dtype=float)
        if margins.ndim != 1 or not 2 <= margins.size <= 6:
            raise ValueError(f"{label} must contain 2–6 margins.")
        if not np.isfinite(margins).all() or np.any(margins < 0):
            raise ValueError(f"{label} must be finite and non-negative.")
        if np.any(margins != np.floor(margins)):
            raise ValueError(f"{label} must be whole numbers.")
        integer_margins = [int(value) for value in margins]
        if any(value > np.iinfo(np.int64).max for value in integer_margins):
            raise ValueError(f"{label} exceed the supported integer range.")
        return np.asarray(integer_margins, dtype=np.int64)

    row_margins = validate_margins(row_margins, "Row margins")
    column_margins = validate_margins(column_margins, "Column margins")
    row_total = sum(int(value) for value in row_margins)
    column_total = sum(int(value) for value in column_margins)
    if row_total <= 0:
        raise ValueError("Contingency-table margins must have a positive total.")
    if row_total > np.iinfo(np.int64).max or column_total > np.iinfo(np.int64).max:
        raise ValueError("Contingency-table total exceeds the supported integer range.")
    if row_total != column_total:
        raise ValueError("Row and column margins must have the same total.")
    rng = np.random.default_rng(seed)
    samples = stats.random_table.rvs(
        row_margins, column_margins, size=size, random_state=rng
    )
    return np.asarray(samples), "Patefield fixed-margin table sampling"


def sample_multinomial(
    probabilities: np.ndarray, trials: int, size: int, seed: int
) -> tuple[np.ndarray, str]:
    _validate_sample_size(size)
    trials = _whole_number(trials, "Multinomial trials")
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 1 or probabilities.size < 2:
        raise ValueError("Multinomial needs at least two category probabilities.")
    if not np.isfinite(probabilities).all() or np.any(probabilities < 0):
        raise ValueError("Category probabilities must be finite and non-negative.")
    if not np.isclose(np.sum(probabilities), 1.0, rtol=0.0, atol=1e-10):
        raise ValueError("Category probabilities must sum to 1.")
    if trials < 1:
        raise ValueError("Multinomial trials must be at least 1.")
    rng = np.random.default_rng(seed)
    return rng.multinomial(trials, probabilities, size=size), "Multinomial sampling"


def sample_dirichlet(
    concentrations: np.ndarray, size: int, seed: int
) -> tuple[np.ndarray, str]:
    _validate_sample_size(size)
    concentrations = _validate_concentrations(concentrations)
    rng = np.random.default_rng(seed)
    return _dirichlet_samples(rng, concentrations, size), "Gamma normalization"


def sample_multivariate_gamma(
    common_shape: float,
    independent_shapes: np.ndarray,
    scale: float,
    size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    _validate_sample_size(size)
    if not math.isfinite(common_shape) or common_shape < 0:
        raise ValueError("Common gamma shape must be finite and non-negative.")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Gamma scale must be finite and greater than zero.")
    independent_shapes = _validate_concentrations(independent_shapes)
    rng = np.random.default_rng(seed)
    if common_shape == 0:
        shared = np.zeros((size, 1))
    else:
        shared = rng.gamma(common_shape, scale, size=(size, 1))
    independent = rng.gamma(
        shape=independent_shapes, scale=scale,
        size=(size, independent_shapes.size),
    )
    samples = shared + independent
    means = scale * (common_shape + independent_shapes)
    covariance = np.full(
        (independent_shapes.size, independent_shapes.size),
        common_shape * scale**2,
    )
    np.fill_diagonal(
        covariance, (common_shape + independent_shapes) * scale**2
    )
    if not np.isfinite(samples).all() or not np.isfinite(covariance).all():
        raise ValueError("The multivariate gamma sample exceeded the numeric range.")
    return samples, means, covariance, "Shared gamma component plus independent gammas"


def sample_kibble_multivariate_gamma(
    shape: float,
    correlation: float,
    scale: float,
    dimension: int,
    size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    _validate_sample_size(size)
    if not math.isfinite(shape) or shape <= 0:
        raise ValueError("Kibble gamma shape must be finite and greater than zero.")
    if not math.isfinite(correlation) or not 0 <= correlation < 1:
        raise ValueError("Kibble gamma correlation must satisfy 0 ≤ ρ < 1.")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Kibble gamma scale must be finite and greater than zero.")
    if not 2 <= dimension <= 6:
        raise ValueError("Kibble gamma dimension must be between 2 and 6.")
    rng = np.random.default_rng(seed)
    latent_count = rng.negative_binomial(shape, 1 - correlation, size=size)
    conditional_shapes = shape + latent_count
    samples = rng.gamma(
        shape=conditional_shapes[:, None],
        scale=scale * (1 - correlation),
        size=(size, dimension),
    )
    theoretical_mean = np.full(dimension, shape * scale)
    covariance = np.full(
        (dimension, dimension), shape * correlation * scale**2
    )
    np.fill_diagonal(covariance, shape * scale**2)
    if not np.isfinite(samples).all() or not np.isfinite(covariance).all():
        raise ValueError("The Kibble gamma sample exceeded the numeric range.")
    return samples, theoretical_mean, covariance, "Negative-binomial gamma mixture"


def sample_multivariate_beta_ii(
    numerator_shapes: np.ndarray,
    denominator_shape: float,
    size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray | None, str]:
    _validate_sample_size(size)
    numerator_shapes = _validate_concentrations(numerator_shapes)
    if not math.isfinite(denominator_shape) or denominator_shape <= 0:
        raise ValueError("Shared denominator shape must be finite and greater than zero.")
    rng = np.random.default_rng(seed)
    numerator = rng.gamma(
        shape=numerator_shapes, scale=1, size=(size, numerator_shapes.size)
    )
    denominator = rng.gamma(denominator_shape, 1, size=(size, 1))
    if np.any(denominator <= 0) or not np.isfinite(denominator).all():
        raise ValueError("The shared beta-II denominator was numerically zero or non-finite.")
    samples = numerator / denominator
    if not np.isfinite(samples).all():
        raise ValueError("The multivariate beta-II sample exceeded the numeric range.")
    theoretical_mean = (
        numerator_shapes / (denominator_shape - 1)
        if denominator_shape > 1
        else None
    )
    return samples, theoretical_mean, "Independent gamma numerators over a shared gamma denominator"


def sample_uniform_order_statistics(
    dimension: int, size: int, seed: int
) -> tuple[np.ndarray, np.ndarray, str]:
    _validate_sample_size(size)
    if not 2 <= dimension <= 6:
        raise ValueError("Order-statistic dimension must be between 2 and 6.")
    rng = np.random.default_rng(seed)
    samples = np.sort(rng.random((size, dimension)), axis=1)
    theoretical_mean = np.arange(1, dimension + 1, dtype=float) / (dimension + 1)
    return samples, theoretical_mean, "Sorting independent Uniform(0,1) variates"


def sample_uniform_sphere(
    dimension: int, size: int, seed: int
) -> tuple[np.ndarray, str]:
    _validate_sample_size(size)
    if not 2 <= dimension <= 6:
        raise ValueError("Sphere dimension must be between 2 and 6.")
    rng = np.random.default_rng(seed)
    samples = rng.standard_normal((size, dimension))
    lengths = np.linalg.norm(samples, axis=1)
    if np.any(lengths == 0) or not np.isfinite(lengths).all():
        raise ValueError("Could not normalize the Gaussian sphere proposal.")
    return samples / lengths[:, None], "Normalized independent standard normals"


def sample_uniform_ball(
    dimension: int, size: int, seed: int
) -> tuple[np.ndarray, str]:
    _validate_sample_size(size)
    if not 2 <= dimension <= 6:
        raise ValueError("Ball dimension must be between 2 and 6.")
    rng = np.random.default_rng(seed)
    directions = rng.standard_normal((size, dimension))
    lengths = np.linalg.norm(directions, axis=1)
    if np.any(lengths == 0) or not np.isfinite(lengths).all():
        raise ValueError("Could not normalize the Gaussian ball proposal.")
    radii = rng.random(size) ** (1 / dimension)
    return directions / lengths[:, None] * radii[:, None], "Uniform direction and volume-correct radius"


def sample_random_permutations(
    dimension: int, size: int, seed: int
) -> tuple[np.ndarray, np.ndarray, str]:
    _validate_sample_size(size)
    if not 2 <= dimension <= 6:
        raise ValueError("Permutation dimension must be between 2 and 6.")
    rng = np.random.default_rng(seed)
    samples = np.argsort(rng.random((size, dimension)), axis=1) + 1
    theoretical_mean = np.full(dimension, (dimension + 1) / 2)
    return samples, theoretical_mean, "Independent continuous keys and rank ordering"


def sample_homogeneous_poisson_point_process(
    dimension: int,
    intensity: float,
    side_length: float,
    size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, str]:
    _validate_sample_size(size)
    if not 2 <= dimension <= 6:
        raise ValueError("Point-process dimension must be between 2 and 6.")
    if not math.isfinite(intensity) or intensity < 0:
        raise ValueError("Point-process intensity must be finite and non-negative.")
    if not math.isfinite(side_length) or side_length <= 0:
        raise ValueError("Region side length must be finite and greater than zero.")
    try:
        expected_count = intensity * side_length**dimension
        expected_total = expected_count * size
    except OverflowError as error:
        raise ValueError("The expected point-process count is too large.") from error
    if not math.isfinite(expected_total) or expected_total > 1_000_000:
        raise ValueError("Expected total point count must not exceed 1,000,000.")
    rng = np.random.default_rng(seed)
    counts = rng.poisson(expected_count, size=size)
    total_points = int(np.sum(counts))
    if total_points > 1_000_000:
        raise ValueError("Generated point count exceeded the 1,000,000 point limit.")
    points = rng.random((total_points, dimension)) * side_length
    return counts, points, "Poisson counts with uniform locations in the hypercube"


def _validate_concentrations(concentrations: np.ndarray) -> np.ndarray:
    concentrations = np.asarray(concentrations, dtype=float)
    if concentrations.ndim != 1 or concentrations.size < 2:
        raise ValueError("Dirichlet needs at least two concentration parameters.")
    if not np.isfinite(concentrations).all() or np.any(concentrations <= 0):
        raise ValueError("Dirichlet concentrations must be finite and greater than zero.")
    with np.errstate(over="ignore"):
        concentration_total = np.sum(concentrations)
    if not math.isfinite(float(concentration_total)):
        raise ValueError("The sum of Dirichlet concentrations must be finite.")
    return concentrations


def _dirichlet_samples(
    rng: np.random.Generator, concentrations: np.ndarray, size: int
) -> np.ndarray:
    gamma_samples = rng.gamma(
        shape=concentrations, scale=1, size=(size, concentrations.size)
    )
    row_maxima = np.max(gamma_samples, axis=1, keepdims=True)
    if not np.isfinite(gamma_samples).all() or np.any(row_maxima <= 0):
        raise ValueError("Concentrations are outside the numerically stable range.")
    scaled = gamma_samples / row_maxima
    return scaled / np.sum(scaled, axis=1, keepdims=True)


def _multinomial_rows(
    rng: np.random.Generator, probabilities: np.ndarray, trials: int
) -> np.ndarray:
    sample_count, category_count = probabilities.shape
    counts = np.zeros((sample_count, category_count), dtype=np.int64)
    remaining_trials = np.full(sample_count, trials, dtype=np.int64)
    remaining_probability = np.ones(sample_count, dtype=float)
    for category in range(category_count - 1):
        conditional_probability = np.divide(
            probabilities[:, category],
            remaining_probability,
            out=np.zeros(sample_count, dtype=float),
            where=remaining_probability > 0,
        )
        conditional_probability = np.clip(conditional_probability, 0, 1)
        category_counts = rng.binomial(remaining_trials, conditional_probability)
        counts[:, category] = category_counts
        remaining_trials -= category_counts
        remaining_probability -= probabilities[:, category]
    counts[:, -1] = remaining_trials
    return counts


def sample_dirichlet_multinomial(
    concentrations: np.ndarray, trials: int, size: int, seed: int
) -> tuple[np.ndarray, str]:
    _validate_sample_size(size)
    trials = _whole_number(trials, "Dirichlet-multinomial trials")
    if trials < 1:
        raise ValueError("Dirichlet-multinomial trials must be at least 1.")
    concentrations = _validate_concentrations(concentrations)
    rng = np.random.default_rng(seed)
    probabilities = _dirichlet_samples(rng, concentrations, size)
    return (
        _multinomial_rows(rng, probabilities, trials),
        "Dirichlet–multinomial compound sampling",
    )


def _parse_vector_input(text: str, dimension: int, label: str) -> np.ndarray:
    values = [value.strip() for value in text.split(",")]
    if len(values) != dimension:
        raise ValueError(f"{label} needs exactly {dimension} comma-separated values.")
    try:
        vector = np.asarray([float(value) for value in values], dtype=float)
    except ValueError as error:
        raise ValueError(f"{label} must contain comma-separated numbers.") from error
    if not np.isfinite(vector).all():
        raise ValueError(f"{label} values must be finite.")
    return vector


def _parse_flexible_vector_input(text: str, label: str) -> np.ndarray:
    values = [value.strip() for value in text.split(",")]
    if not 2 <= len(values) <= 6:
        raise ValueError(f"{label} needs 2–6 comma-separated values.")
    try:
        vector = np.asarray([float(value) for value in values], dtype=float)
    except ValueError as error:
        raise ValueError(f"{label} must contain comma-separated numbers.") from error
    if not np.isfinite(vector).all():
        raise ValueError(f"{label} values must be finite.")
    return vector


def _parse_matrix_input(text: str, dimension: int, label: str) -> np.ndarray:
    rows = [row.strip() for row in text.split(";")]
    if len(rows) != dimension:
        raise ValueError(f"{label} needs exactly {dimension} semicolon-separated rows.")
    try:
        matrix = np.asarray(
            [[float(value.strip()) for value in row.split(",")] for row in rows],
            dtype=float,
        )
    except ValueError as error:
        raise ValueError(f"{label} must contain comma-separated numeric rows.") from error
    if matrix.shape != (dimension, dimension):
        raise ValueError(f"Each row of {label} needs exactly {dimension} values.")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{label} values must be finite.")
    return matrix


def _parse_flexible_matrix_input(text: str, label: str) -> np.ndarray:
    rows = [row.strip() for row in text.split(";")]
    if not 2 <= len(rows) <= 6:
        raise ValueError(f"{label} needs 2–6 semicolon-separated rows.")
    try:
        matrix = np.asarray(
            [[float(value.strip()) for value in row.split(",")] for row in rows],
            dtype=float,
        )
    except ValueError as error:
        raise ValueError(f"{label} must contain comma-separated numeric rows.") from error
    if not 2 <= matrix.shape[1] <= 6 or any(len(row.split(",")) != matrix.shape[1] for row in rows):
        raise ValueError(f"{label} must have 2–6 columns with the same width per row.")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{label} values must be finite.")
    return matrix


def sample_multivariate_hypergeometric(
    population: np.ndarray, draws: int, size: int, seed: int
) -> tuple[np.ndarray, str]:
    _validate_sample_size(size)
    population = np.asarray(population)
    if population.ndim != 1 or population.size < 2:
        raise ValueError("The population must contain at least two categories.")
    if not np.isfinite(population).all() or np.any(population < 0):
        raise ValueError("Population category sizes must be finite and non-negative.")
    if not np.issubdtype(population.dtype, np.integer):
        if np.any(population != np.floor(population)):
            raise ValueError("Population category sizes must be whole numbers.")
    if np.any(population > np.iinfo(np.int64).max):
        raise ValueError("Population category size exceeds the supported integer range.")
    population = population.astype(np.int64)
    if not np.any(population > 0):
        raise ValueError("Population category sizes must have a positive total.")
    draws = _whole_number(draws, "Draw size")
    total_population = sum(int(category) for category in population)
    if total_population > np.iinfo(np.int64).max:
        raise ValueError("Total population exceeds the supported integer range.")
    if draws < 1 or draws > total_population:
        raise ValueError("Draw size must be between 1 and the total population.")
    rng = np.random.default_rng(seed)
    return (
        rng.multivariate_hypergeometric(population, draws, size=size),
        "Multivariate hypergeometric sampling",
    )


def available_methods(distribution: Distribution) -> tuple[str, ...]:
    methods = ["Inverse transform"]
    if distribution.is_mixture:
        methods.append("Composition (mixture)")
    if distribution.name == "Normal":
        methods.extend(("Box-Muller", "Special transformation"))
    elif distribution.name in {"Gamma", "Chi-square"}:
        methods.extend(("Marsaglia-Tsang", "Special transformation"))
    elif distribution.name in {
        "Inverse Gaussian (Wald)",
        "von Mises",
        "Exponential power (generalized normal)",
        "Stable",
        "Cauchy",
        "Pearson Type IV",
        "Dipole",
    }:
        methods.append("Special transformation")

    bounded = distribution.name in {"Uniform", "Triangular"}
    bounded |= distribution.name == "Beta" and (
        distribution.parameters["Alpha"] >= 1
        and distribution.parameters["Beta"] >= 1
    )
    bounded |= distribution.name == "Bernoulli"
    bounded |= distribution.name == "Binomial" and distribution.parameters["Trials"] <= 10000
    bounded |= distribution.name == "Discrete uniform" and (
        distribution.parameters["High"] - distribution.parameters["Low"] <= 10000
    )
    if bounded:
        methods.append("Acceptance-rejection")
    return tuple(methods)


def theoretical_moments(distribution: Distribution) -> tuple[float, float]:
    if distribution.is_mixture:
        p = distribution.parameters
        weight = p["Weight 1"]
        mean = weight * p["Mean 1"] + (1 - weight) * p["Mean 2"]
        variance = (
            weight * (p["Std dev 1"] ** 2 + (p["Mean 1"] - mean) ** 2)
            + (1 - weight)
            * (p["Std dev 2"] ** 2 + (p["Mean 2"] - mean) ** 2)
        )
        return mean, math.sqrt(variance)
    if distribution.name == "Pearson Type IV":
        p = distribution.parameters
        shape, skew = p["Shape m"], p["Skew ν"]
        if shape <= 1:
            return math.nan, math.inf
        mean = p["Location"] - p["Scale"] * skew / (2 * shape - 2)
        if shape <= 1.5:
            return mean, math.inf
        variance = (
            (2 * shape - 2) ** 2 + skew**2
        ) / ((2 * shape - 2) ** 2 * (2 * shape - 3))
        return mean, p["Scale"] * math.sqrt(variance)
    if distribution.name == "Dipole":
        p = distribution.parameters
        if math.isclose(p["A"] ** 2, 1.0, rel_tol=0.0, abs_tol=1e-14) and math.isclose(
            p["B"], 0.0, rel_tol=0.0, abs_tol=1e-14
        ):
            return 0.0, 1.0
        return math.nan, math.inf
    return float(distribution.frozen.mean()), float(distribution.frozen.std())


FORMULAS = {
    "Normal": "f(x) = exp(-½((x−μ)/σ)²) / (σ√(2π))",
    "Uniform": "f(x) = 1/(b−a),  a ≤ x ≤ b",
    "Exponential": "f(x) = exp(−x/θ)/θ,  x ≥ 0",
    "Gamma": "f(x) = x^(α−1) exp(−x/θ) / (Γ(α) θ^α),  x > 0",
    "Beta": "f(x) = x^(α−1)(1−x)^(β−1) / B(α,β),  0 < x < 1",
    "Weibull": "f(x) = (k/λ)(x/λ)^(k−1) exp(−(x/λ)^k),  x ≥ 0",
    "Lognormal": "f(x) = exp(−(ln x−μ)²/(2σ²)) / (xσ√(2π)),  x > 0",
    "Logistic": "f(x) = exp(−z) / (s(1+exp(−z))²),  z=(x−μ)/s",
    "Triangular": (
        "f(x) = 2(x−a)/((b−a)(c−a)),  a ≤ x ≤ c\n"
        "       2(b−x)/((b−a)(b−c)),  c < x ≤ b"
    ),
    "Chi-square": "f(x) = x^(ν/2−1) exp(−x/2) / (2^(ν/2) Γ(ν/2)),  x > 0",
    "Student's t": (
        "f(x) = Γ((ν+1)/2) / (√(νπ) Γ(ν/2))"
        " · (1+x²/ν)^(-(ν+1)/2)"
    ),
    "F": (
        "f(x) = (ν₁/ν₂)^(ν₁/2) x^(ν₁/2−1)"
        " / (B(ν₁/2,ν₂/2)(1+ν₁x/ν₂)^((ν₁+ν₂)/2))"
    ),
    "Inverse Gaussian (Wald)": (
        "f(x) = √(λ/(2πx³)) exp(−λ(x−μ)²/(2μ²x)),  x > 0"
    ),
    "von Mises": (
        "f(x) = exp(κ cos(x−μ)) / (2π I₀(κ)),  −π ≤ x ≤ π (periodic)"
    ),
    "Exponential power (generalized normal)": (
        "f(x) = β exp(−|(x−μ)/α|^β) / (2α Γ(1/β))"
    ),
    "Stable": (
        "Stable family (SciPy S₁ parameterization); density is specified by its "
        "characteristic function."
    ),
    "Pearson Type III": (
        "Pearson Type III density; a shifted gamma form for nonzero skewness "
        "(normal limit at zero skewness)."
    ),
    "Pearson Type I": (
        "f(x) = (x−a)^(α−1)(b−x)^(β−1) / "
        "[B(α,β)(b−a)^(α+β−1)],  a < x < b"
    ),
    "Pearson Type II": (
        "f(x) = [1−z²]^(m−1) / [s B(1/2,m)],  z=(x−μ)/s, |z|<1"
    ),
    "Pearson Type IV": (
        "f(x) ∝ [1+z²]^−m exp[−ν atan(z)],  z=(x−μ)/s, m>1/2"
    ),
    "Pearson Type V": (
        "f(x) = β^α exp[−β/(x−μ)] / [Γ(α)(x−μ)^(α+1)],  x>μ"
    ),
    "Pearson Type VI": (
        "f(x) = y^(α−1)(1+y)^−(α+β) / [s B(α,β)], "
        "y=(x−μ)/s>0"
    ),
    "Cauchy": "f(x) = 1/(πγ[1+((x−x₀)/γ)²])",
    "Dipole": (
        "f(x) = (1−A²−B²)/(π(1+x²)) "
        "+ 2(A+Bx)²/(π(1+x²)²),  A²+B²≤1"
    ),
    "Kolmogorov-Smirnov statistic": (
        "Dₙ = supₓ |Fₙ(x)−F(x)|,  0 ≤ Dₙ ≤ 1"
    ),
    "Burr XII": (
        "f(x) = cd/θ · y^(c−1)/(1+y^c)^(d+1),  y=(x−μ)/θ ≥ 0"
    ),
    "Pareto": "f(x) = α xₘ^α / x^(α+1),  x ≥ xₘ",
    "Gumbel (extreme value)": (
        "f(x) = exp(−z−exp(−z))/β,  z=(x−μ)/β"
    ),
    "Generalized gamma": (
        "f(x) = c y^(ac−1) exp(−y^c)/(θΓ(a)),  y=(x−μ)/θ > 0"
    ),
    "Bernoulli": "P(X=k) = p^k(1−p)^(1−k),  k ∈ {0,1}",
    "Binomial": "P(X=k) = C(n,k) p^k(1−p)^(n−k),  k=0,…,n",
    "Geometric": "P(X=k) = p(1−p)^(k−1),  k=1,2,…",
    "Poisson": "P(X=k) = exp(−λ) λ^k / k!,  k=0,1,…",
    "Negative binomial": (
        "P(X=k) = C(k+r−1,k) p^r(1−p)^k,  k=0,1,…"
    ),
    "Discrete uniform": "P(X=k) = 1/(b−a+1),  k=a,…,b",
    "Ansari-Bradley statistic": (
        "W = Σᵢ min(Rᵢ, N+1−Rᵢ); exact null law from choosing n₁ of N pooled ranks"
    ),
    "Normal mixture": (
        "f(x) = w φ(x;μ₁,σ₁) + (1−w) φ(x;μ₂,σ₂)"
    ),
}

PARAMETER_SYMBOLS = {
    "Normal": (("Mean", "μ"), ("Std dev", "σ")),
    "Uniform": (("Low", "a"), ("High", "b")),
    "Exponential": (("Scale", "θ"),),
    "Gamma": (("Shape", "α"), ("Scale", "θ")),
    "Beta": (("Alpha", "α"), ("Beta", "β")),
    "Weibull": (("Shape", "k"), ("Scale", "λ")),
    "Lognormal": (("Mu (log)", "μ"), ("Sigma (log)", "σ")),
    "Logistic": (("Location", "μ"), ("Scale", "s")),
    "Triangular": (("Low", "a"), ("Mode", "c"), ("High", "b")),
    "Chi-square": (("Degrees of freedom", "ν"),),
    "Student's t": (("Degrees of freedom", "ν"),),
    "F": (("Numerator df", "ν₁"), ("Denominator df", "ν₂")),
    "Inverse Gaussian (Wald)": (("Mean", "μ"), ("Shape", "λ")),
    "von Mises": (("Mean direction (radians)", "μ"), ("Concentration", "κ")),
    "Exponential power (generalized normal)": (
        ("Shape", "β"), ("Location", "μ"), ("Scale", "α"),
    ),
    "Stable": (
        ("Alpha", "α"), ("Beta", "β"), ("Location", "δ"), ("Scale", "γ"),
    ),
    "Pearson Type III": (
        ("Skewness", "γ₁"), ("Location", "μ"), ("Scale", "σ"),
    ),
    "Pearson Type I": (
        ("Alpha", "α"), ("Beta", "β"), ("Low", "a"), ("High", "b"),
    ),
    "Pearson Type II": (
        ("Shape", "m"), ("Location", "μ"), ("Scale", "s"),
    ),
    "Pearson Type IV": (
        ("Shape m", "m"), ("Skew ν", "ν"), ("Location", "μ"), ("Scale", "s"),
    ),
    "Pearson Type V": (
        ("Shape", "α"), ("Scale", "β"), ("Location", "μ"),
    ),
    "Pearson Type VI": (
        ("Alpha", "α"), ("Beta", "β"), ("Location", "μ"), ("Scale", "s"),
    ),
    "Cauchy": (("Location", "x₀"), ("Scale", "γ")),
    "Dipole": (("A", "A"), ("B", "B")),
    "Kolmogorov-Smirnov statistic": (("Sample size", "n"),),
    "Burr XII": (
        ("Shape c", "c"), ("Shape d", "d"), ("Location", "μ"), ("Scale", "θ"),
    ),
    "Pareto": (("Shape", "α"), ("Scale", "xₘ")),
    "Gumbel (extreme value)": (("Location", "μ"), ("Scale", "β")),
    "Generalized gamma": (
        ("Shape a", "a"), ("Shape c", "c"), ("Location", "μ"), ("Scale", "θ"),
    ),
    "Bernoulli": (("Probability", "p"),),
    "Binomial": (("Trials", "n"), ("Probability", "p")),
    "Geometric": (("Probability", "p"),),
    "Poisson": (("Rate", "λ"),),
    "Negative binomial": (("Successes", "r"), ("Probability", "p")),
    "Discrete uniform": (("Low", "a"), ("High", "b")),
    "Ansari-Bradley statistic": (
        ("First sample size", "n₁"), ("Second sample size", "n₂"),
    ),
    "Normal mixture": (
        ("Weight 1", "w"), ("Mean 1", "μ₁"), ("Std dev 1", "σ₁"),
        ("Mean 2", "μ₂"), ("Std dev 2", "σ₂"),
    ),
}


def distribution_reference(distribution: Distribution) -> str:
    if distribution.name == "Triangular":
        low = distribution.parameters["Low"]
        mode = distribution.parameters["Mode"]
        high = distribution.parameters["High"]
        if mode == low:
            formula = "f(x) = 2(b−x)/(b−a)²,  a ≤ x ≤ b"
        elif mode == high:
            formula = "f(x) = 2(x−a)/(b−a)²,  a ≤ x ≤ b"
        else:
            formula = FORMULAS[distribution.name]
    else:
        formula = FORMULAS[distribution.name]
    parameter_values = ", ".join(
        f"{symbol}={distribution.parameters[key]:g}"
        for key, symbol in PARAMETER_SYMBOLS[distribution.name]
    )
    return f"{formula}\n{parameter_values}"


class RandomVariateLab:
    def __init__(self, root: tk.Tk, mode: str = "both") -> None:
        if mode not in {"both", "univariate", "multivariate"}:
            raise ValueError(f"Unknown app mode: {mode}")
        self.root = root
        self.mode = mode
        mode_title = {
            "both": "Simulation Workbench",
            "univariate": "Univariate",
            "multivariate": "Multivariate",
        }[mode]
        self.root.title(f"Random Variate Lab // {mode_title}")
        self.root.geometry("1260x820")
        self.root.minsize(1000, 680)
        self.root.configure(bg=BG)
        self.parameter_vars: dict[str, tk.StringVar] = {}
        self.parameter_widgets: list[tk.Widget] = []
        self.run_count = 0
        self._build_ui()
        self.run_simulation()

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=22, pady=(18, 12))
        tk.Label(header, text="RV LAB", fg=CYAN, bg=BG,
                 font=("Segoe UI", 20, "bold")).pack(side="left")
        tk.Label(header, text="  //  RANDOM VARIATE GENERATION",
                 fg=MUTED, bg=BG, font=("Segoe UI", 10, "bold")).pack(side="left", pady=(6, 0))
        self.status = tk.Label(header, text="READY", fg=AMBER, bg=BG,
                               font=("Consolas", 10, "bold"))
        self.status.pack(side="right", pady=(8, 0))

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=22, pady=(0, 18))
        body.columnconfigure(0, weight=0, minsize=330)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        controls = tk.Frame(body, bg=CARD, highlightbackground=EDGE, highlightthickness=1)
        controls.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        tk.Label(controls, text="MODEL CONTROLS", fg=MUTED, bg=CARD,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=16, pady=(9, 4))

        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("RV.TNotebook", background=CARD, borderwidth=0)
        style.configure(
            "RV.TNotebook.Tab",
            background="#000000",
            foreground=CYAN,
            padding=(9, 5),
            font=("Segoe UI", 8, "bold"),
        )
        style.map(
            "RV.TNotebook.Tab",
            background=[("selected", "#ffffff")],
            foreground=[("selected", "#000000")],
        )
        if self.mode == "both":
            self.model_tabs = ttk.Notebook(controls, style="RV.TNotebook")
            self.model_tabs.pack(fill="x", padx=10, pady=(2, 4))
            tab_parent = self.model_tabs
        else:
            self.model_tabs = None
            tab_parent = controls
        self.univariate_tab = tk.Frame(tab_parent, bg=CARD)
        self.multivariate_tab = tk.Frame(tab_parent, bg=CARD)
        if self.mode == "both":
            self.model_tabs.add(self.univariate_tab, text="UNIVARIATE")
            self.model_tabs.add(self.multivariate_tab, text="MULTIVARIATE")
            self.model_tabs.bind("<<NotebookTabChanged>>", self._model_tab_changed)
        else:
            selected_tab = (
                self.univariate_tab
                if self.mode == "univariate"
                else self.multivariate_tab
            )
            selected_tab.pack(fill="x", padx=10, pady=(2, 4))

        self.distribution_var = tk.StringVar(value="Normal")
        self.method_var = tk.StringVar(value="Automatic")
        self.univariate_group_var = tk.StringVar(value="All")
        self._combo(
            self.univariate_tab,
            "DISTRIBUTION GROUP",
            self.univariate_group_var,
            ("All", "Continuous", "Discrete"),
            self._univariate_group_changed,
        )
        self.distribution_combo = self._combo(
            self.univariate_tab,
            "DISTRIBUTION",
            self.distribution_var,
            tuple(sorted(DISTRIBUTIONS)),
            self._distribution_changed,
        )
        self.method_combo = self._combo(
            self.univariate_tab, "GENERATION METHOD", self.method_var, METHODS,
            self._method_changed
        )

        self.parameter_frame = tk.Frame(self.univariate_tab, bg=CARD)
        self.parameter_frame.pack(fill="x", padx=16, pady=(2, 4))
        self._make_parameters()
        self._refresh_method_choices()

        self.multivariate_family_groups = {
            "Continuous-valued": (
                "Gaussian copula (Beta marginals)",
                "Gaussian copula (Gamma marginals)",
                "Gaussian copula (Uniform marginals)",
                "Multivariate Normal",
                "Multivariate Student t",
                "Kibble multivariate gamma",
                "Multivariate beta type II",
                "Multivariate gamma (common shock)",
                "Noncentral Wishart",
                "Random correlation matrix",
                "Sample covariance matrix",
                "Wishart",
                "Dirichlet",
            ),
            "Count-valued": (
                "Bivariate discrete joint PMF",
                "Contingency table",
                "Multinomial",
                "Multivariate hypergeometric",
                "Dirichlet-multinomial",
            ),
            "Processes, order, and geometry": (
                "Homogeneous Poisson point process",
                "Multivariate AR(1) time series",
                "Random permutation",
                "Uniform order statistics",
                "Uniform points in a ball",
                "Uniform points on a sphere",
            ),
        }
        self.multivariate_group_var = tk.StringVar(value="All")
        self._combo(
            self.multivariate_tab,
            "DISTRIBUTION GROUP",
            self.multivariate_group_var,
            ("All", *self.multivariate_family_groups),
            self._multivariate_group_changed,
        )
        self.multivariate_family_var = tk.StringVar(value="Multivariate Normal")
        self.multivariate_family_combo = self._combo(
            self.multivariate_tab,
            "MULTIVARIATE DISTRIBUTION",
            self.multivariate_family_var,
            tuple(
                sorted(
                    family
                    for families in self.multivariate_family_groups.values()
                    for family in families
                )
            ),
            self._multivariate_family_changed,
        )
        self.multivariate_dimension_var = tk.StringVar(value="2")
        self._combo(
            self.multivariate_tab,
            "DIMENSION / CATEGORY COUNT (2–6)",
            self.multivariate_dimension_var,
            ("2", "3", "4", "5", "6"),
            self._multivariate_dimension_changed,
        )
        self.multivariate_family_label = tk.Label(
            self.multivariate_tab,
            text="",
            fg=MUTED,
            bg=CARD,
            font=("Segoe UI", 9, "bold"),
        )
        self.multivariate_family_label.pack(anchor="w", padx=16, pady=(5, 2))
        self.multivariate_parameter_frame = tk.Frame(self.multivariate_tab, bg=CARD)
        self.multivariate_parameter_frame.pack(fill="x", padx=16, pady=(2, 4))
        self.multivariate_parameter_vars: dict[str, tk.StringVar] = {}
        self._make_multivariate_parameters()

        self.sample_var = tk.StringVar(value="5000")
        self.seed_var = tk.StringVar(value="42")
        self._entry(controls, "SAMPLE SIZE", self.sample_var)
        self._entry(controls, "START SEED (increments each run)", self.seed_var)

        tk.Button(controls, text="GENERATE  //  RUN", command=self.run_simulation,
                  bg=CYAN, fg=BG, activebackground="#8af5d5", relief="flat",
                  font=("Segoe UI", 10, "bold"), cursor="hand2").pack(
                      fill="x", padx=16, pady=(5, 6), ipady=2
                  )
        self.details_tabs = ttk.Notebook(controls, style="RV.TNotebook")
        self.details_tabs.pack(fill="both", expand=True, padx=10, pady=(2, 8))
        self.generation_tab = tk.Frame(self.details_tabs, bg=CARD)
        self.formula_tab = tk.Frame(self.details_tabs, bg=CARD)
        self.details_tabs.add(self.generation_tab, text="GENERATION & VALUES")
        self.details_tabs.add(self.formula_tab, text="DISTRIBUTION FORMULA")

        self.methods_title = tk.Label(
            self.generation_tab,
            text="METHODS FOR THIS DISTRIBUTION",
            fg=MUTED,
            bg=CARD,
            font=("Segoe UI", 9, "bold"),
        )
        self.methods_title.pack(anchor="w", padx=10, pady=(9, 4))
        self.methods_summary = tk.Label(
            self.generation_tab, text="", fg=TEXT, bg=CARD, justify="left", anchor="w",
            wraplength=260, font=("Segoe UI", 9),
        )
        self.methods_summary.pack(fill="x", padx=10, pady=(0, 12))
        self.formula_summary = tk.Label(
            self.formula_tab, text="", fg=TEXT, bg=CARD, justify="left", anchor="nw",
            wraplength=260, font=("Cambria Math", 9),
        )
        self.formula_summary.pack(fill="x", padx=10, pady=10)
        self.summary = tk.Label(self.generation_tab, text="No sample generated",
                                fg=AMBER, bg=CARD, justify="left", anchor="w",
                                wraplength=260,
                                font=("Consolas", 9))
        self.summary.pack(fill="x", padx=10, pady=(0, 10))

        plots = tk.Frame(body, bg=CARD, highlightbackground=EDGE, highlightthickness=1)
        plots.grid(row=0, column=1, sticky="nsew")
        plots.rowconfigure(0, weight=1)
        plots.columnconfigure(0, weight=1)
        self.plot_tabs = ttk.Notebook(plots, style="RV.TNotebook")
        self.plot_tabs.pack(fill="both", expand=True, padx=8, pady=(4, 8))
        self.distribution_plot_tab = tk.Frame(self.plot_tabs, bg=CARD)
        self.monte_carlo_tab = tk.Frame(self.plot_tabs, bg=CARD)
        multivariate = self.mode == "multivariate"
        self.plot_tabs.add(
            self.distribution_plot_tab,
            text="SAMPLE VIEW" if multivariate else "DISTRIBUTION",
        )
        self.plot_tabs.add(
            self.monte_carlo_tab,
            text="MEAN CONVERGENCE" if multivariate else "MONTE CARLO",
        )
        self.figure = Figure(figsize=(8, 6), dpi=100, facecolor=CARD, constrained_layout=True)
        self.pdf_axis, self.cdf_axis = self.figure.subplots(2, 1)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.distribution_plot_tab)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)
        self.monte_carlo_figure = Figure(
            figsize=(8, 6), dpi=100, facecolor=CARD, constrained_layout=True
        )
        self.monte_carlo_axis = self.monte_carlo_figure.subplots()
        self.monte_carlo_canvas = FigureCanvasTkAgg(
            self.monte_carlo_figure, master=self.monte_carlo_tab
        )
        self.monte_carlo_canvas.get_tk_widget().pack(
            fill="both", expand=True, padx=10, pady=10
        )
    def _combo(self, parent: tk.Widget, title: str, variable: tk.StringVar,
               values: tuple[str, ...], callback: Any = None) -> ttk.Combobox:
        tk.Label(parent, text=title, fg=MUTED, bg=CARD,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=16, pady=(5, 2))
        combo = ttk.Combobox(parent, textvariable=variable, values=values,
                             state="readonly", font=("Segoe UI", 10))
        combo.pack(fill="x", padx=16, pady=(0, 2))
        if callback:
            combo.bind("<<ComboboxSelected>>", callback)
        return combo

    def _entry(self, parent: tk.Widget, title: str, variable: tk.StringVar) -> None:
        tk.Label(parent, text=title, fg=MUTED, bg=CARD,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=16, pady=(5, 2))
        tk.Entry(parent, textvariable=variable, bg="#0b1620", fg=TEXT,
                 insertbackground=TEXT, relief="flat", font=("Consolas", 10)).pack(
                     fill="x", padx=16, ipady=3
                 )

    def _make_parameters(self) -> None:
        for widget in self.parameter_frame.winfo_children():
            widget.destroy()
        self.parameter_vars.clear()
        name = self.distribution_var.get()
        for label, default in DISTRIBUTIONS[name][1]:
            row = tk.Frame(self.parameter_frame, bg=CARD)
            row.pack(fill="x", pady=1)
            tk.Label(row, text=label, fg=TEXT, bg=CARD,
                     font=("Segoe UI", 9)).pack(side="left")
            value = tk.StringVar(value=str(default))
            self.parameter_vars[label] = value
            tk.Entry(row, textvariable=value, width=11, justify="right",
                     bg="#0b1620", fg=TEXT, insertbackground=TEXT,
                     relief="flat", font=("Consolas", 9)).pack(side="right", ipady=2)

    def _make_multivariate_parameters(self) -> None:
        for widget in self.multivariate_parameter_frame.winfo_children():
            widget.destroy()
        self.multivariate_parameter_vars.clear()
        family = self.multivariate_family_var.get()
        dimension = int(self.multivariate_dimension_var.get())
        zeros = ", ".join(["0"] * dimension)
        ones = ["1" if row == column else "0" for row in range(dimension)
                for column in range(dimension)]
        identity = "; ".join(
            ", ".join(ones[row * dimension:(row + 1) * dimension])
            for row in range(dimension)
        )
        if family == "Multivariate Normal":
            self.multivariate_family_label.configure(
                text=f"{dimension}D MULTIVARIATE NORMAL"
            )
            parameters = (("Mean vector", zeros), ("Covariance matrix", identity))
        elif family == "Gaussian copula (Uniform marginals)":
            self.multivariate_family_label.configure(
                text=f"{dimension}D GAUSSIAN COPULA // UNIFORM MARGINALS"
            )
            parameters = (("Latent correlation matrix", identity),)
        elif family == "Gaussian copula (Gamma marginals)":
            self.multivariate_family_label.configure(
                text=f"{dimension}D GAUSSIAN COPULA // GAMMA MARGINALS"
            )
            parameters = (
                ("Shapes (comma-separated)", ", ".join(["2"] * dimension)),
                ("Scales (comma-separated)", ", ".join(["1"] * dimension)),
                ("Latent correlation matrix", identity),
            )
        elif family == "Gaussian copula (Beta marginals)":
            self.multivariate_family_label.configure(
                text=f"{dimension}D GAUSSIAN COPULA // BETA MARGINALS"
            )
            parameters = (
                ("Alpha parameters (comma-separated)", ", ".join(["2"] * dimension)),
                ("Beta parameters (comma-separated)", ", ".join(["2"] * dimension)),
                ("Latent correlation matrix", identity),
            )
        elif family == "Dirichlet":
            self.multivariate_family_label.configure(
                text=f"{dimension}-CATEGORY DIRICHLET"
            )
            parameters = (("Concentrations α (comma-separated)", ", ".join(["2"] * dimension)),)
        elif family == "Multivariate gamma (common shock)":
            self.multivariate_family_label.configure(
                text=f"{dimension}D MULTIVARIATE GAMMA // COMMON SHOCK"
            )
            parameters = (
                ("Common shape α₀", "1"),
                ("Independent shapes αᵢ (comma-separated)", ", ".join(["2"] * dimension)),
                ("Scale", "1"),
            )
        elif family == "Multivariate beta type II":
            self.multivariate_family_label.configure(
                text=f"{dimension}D MULTIVARIATE BETA TYPE II"
            )
            parameters = (
                ("Numerator shapes αᵢ (comma-separated)", ", ".join(["2"] * dimension)),
                ("Shared denominator shape β", "5"),
            )
        elif family == "Kibble multivariate gamma":
            self.multivariate_family_label.configure(
                text=f"{dimension}D KIBBLE MULTIVARIATE GAMMA"
            )
            parameters = (
                ("Shape α", "2"),
                ("Correlation ρ", "0.5"),
                ("Scale θ", "1"),
            )
        elif family == "Multinomial":
            self.multivariate_family_label.configure(
                text=f"{dimension}-CATEGORY MULTINOMIAL"
            )
            probabilities = [f"{1 / dimension:.15g}"] * dimension
            parameters = (
                ("Trials per vector", "20"),
                ("Probabilities (comma-separated)", ", ".join(probabilities)),
            )
        elif family == "Multivariate Student t":
            self.multivariate_family_label.configure(
                text=f"{dimension}D MULTIVARIATE STUDENT T"
            )
            parameters = (
                ("Degrees of freedom", "5"),
                ("Mean vector", zeros),
                ("Scale matrix", identity),
            )
        elif family == "Wishart":
            self.multivariate_family_label.configure(text=f"{dimension}×{dimension} WISHART")
            parameters = (
                ("Degrees of freedom", str(dimension + 3)),
                ("Scale matrix", identity),
            )
        elif family == "Noncentral Wishart":
            self.multivariate_family_label.configure(
                text=f"{dimension}×{dimension} NONCENTRAL WISHART"
            )
            parameters = (
                ("Degrees of freedom", str(dimension + 3)),
                ("Scale matrix", identity),
                ("Mean-shift Gram matrix Ω", "; ".join(
                    ", ".join("0" for _ in range(dimension))
                    for _ in range(dimension)
                )),
            )
        elif family == "Random correlation matrix":
            self.multivariate_family_label.configure(
                text=f"{dimension}×{dimension} RANDOM CORRELATION MATRIX"
            )
            parameters = (("Degrees of freedom", str(dimension + 3)),)
        elif family == "Sample covariance matrix":
            self.multivariate_family_label.configure(
                text=f"{dimension}×{dimension} SAMPLE COVARIANCE MATRIX"
            )
            parameters = (
                ("Sample size", str(dimension + 4)),
                ("Population covariance matrix", identity),
            )
        elif family == "Bivariate discrete joint PMF":
            self.multivariate_family_label.configure(
                text=f"{dimension}×{dimension} BIVARIATE DISCRETE JOINT PMF"
            )
            probability = f"{1 / (dimension * dimension):.15g}"
            parameters = (
                ("Joint probability matrix", "; ".join(
                    ", ".join(probability for _ in range(dimension))
                    for _ in range(dimension)
                )),
            )
        elif family == "Contingency table":
            self.multivariate_family_label.configure(
                text="R×C CONTINGENCY TABLE // FIXED MARGINS"
            )
            margins = ", ".join(["10"] * dimension)
            parameters = (
                ("Row margins (comma-separated)", margins),
                ("Column margins (comma-separated)", margins),
            )
        elif family == "Multivariate hypergeometric":
            self.multivariate_family_label.configure(
                text=f"{dimension}-CATEGORY MULTIVARIATE HYPERGEOMETRIC"
            )
            populations = [str(max(20, 100 // dimension))] * dimension
            parameters = (
                ("Population counts (comma-separated)", ", ".join(populations)),
                ("Draw size", "10"),
            )
        elif family == "Dirichlet-multinomial":
            self.multivariate_family_label.configure(
                text=f"{dimension}-CATEGORY DIRICHLET-MULTINOMIAL"
            )
            parameters = (
                ("Trials per vector", "20"),
                ("Concentrations α (comma-separated)", ", ".join(["2"] * dimension)),
            )
        elif family == "Multivariate AR(1) time series":
            self.multivariate_family_label.configure(
                text=f"{dimension}D STATIONARY MULTIVARIATE AR(1) TIME SERIES"
            )
            transition = "; ".join(
                ", ".join("0.5" if row == column else "0" for column in range(dimension))
                for row in range(dimension)
            )
            parameters = (
                ("Transition matrix A", transition),
                ("Innovation covariance Q", identity),
            )
        elif family == "Homogeneous Poisson point process":
            self.multivariate_family_label.configure(
                text=f"{dimension}D HOMOGENEOUS POISSON POINT PROCESS"
            )
            parameters = (
                ("Intensity per unit volume λ", "3"),
                ("Region side length", "1"),
            )
        elif family in {
            "Random permutation",
            "Uniform order statistics",
            "Uniform points in a ball",
            "Uniform points on a sphere",
        }:
            self.multivariate_family_label.configure(
                text=f"{dimension}D {family.upper()}"
            )
            parameters = ()
        else:
            raise ValueError(f"Unknown multivariate distribution: {family}")
        for label, default in parameters:
            variable = tk.StringVar(value=str(default))
            self.multivariate_parameter_vars[label] = variable
            self._entry(self.multivariate_parameter_frame, label.upper(), variable)

    def _distribution_changed(self, _event: Any = None) -> None:
        self._make_parameters()
        self._refresh_method_choices()
        self.run_simulation()

    def _univariate_group_changed(self, _event: Any = None) -> None:
        group = self.univariate_group_var.get()
        if group == "All":
            choices = tuple(sorted(DISTRIBUTIONS))
        else:
            choices = tuple(
                sorted(
                    name
                    for name, (kind, _) in DISTRIBUTIONS.items()
                    if kind == group.lower()
                )
            )
        self.distribution_combo.configure(values=choices)
        if self.distribution_var.get() not in choices:
            self.distribution_var.set(choices[0])
        self._distribution_changed()

    def _multivariate_family_changed(self, _event: Any = None) -> None:
        self._make_multivariate_parameters()
        self.run_simulation()

    def _multivariate_group_changed(self, _event: Any = None) -> None:
        group = self.multivariate_group_var.get()
        if group == "All":
            choices = tuple(
                sorted(
                    family
                    for families in self.multivariate_family_groups.values()
                    for family in families
                )
            )
        else:
            choices = tuple(sorted(self.multivariate_family_groups[group]))
        self.multivariate_family_combo.configure(values=choices)
        if self.multivariate_family_var.get() not in choices:
            self.multivariate_family_var.set(choices[0])
        self._make_multivariate_parameters()
        self.run_simulation()

    def _multivariate_dimension_changed(self, _event: Any = None) -> None:
        self._make_multivariate_parameters()
        self.run_simulation()

    def _refresh_method_choices(self) -> None:
        params = {name: float(var.get()) for name, var in self.parameter_vars.items()}
        distribution = build_distribution(self.distribution_var.get(), params)
        choices = ("Automatic", *available_methods(distribution))
        self.method_combo.configure(values=choices)
        if self.method_var.get() not in choices:
            self.method_var.set("Automatic")

    def _method_changed(self, _event: Any = None) -> None:
        self.run_simulation()

    def _model_tab_changed(self, _event: Any = None) -> None:
        if self.mode != "both":
            return
        multivariate = self.model_tabs.index("current") == 1
        self.plot_tabs.tab(
            self.distribution_plot_tab,
            text="SAMPLE VIEW" if multivariate else "DISTRIBUTION",
        )
        self.plot_tabs.tab(
            self.monte_carlo_tab,
            text="MEAN CONVERGENCE" if multivariate else "MONTE CARLO",
        )
        self.plot_tabs.select(0)
        self.run_simulation()

    def _plot(self, distribution: Distribution, samples: np.ndarray,
              selected_method: str) -> None:
        self.figure.clear()
        self.pdf_axis, self.cdf_axis = self.figure.subplots(2, 1)
        low, high = distribution.support()
        if not (math.isfinite(low) and math.isfinite(high)):
            low, high = map(float, distribution.ppf([0.001, 0.999]))
        if not high > low:
            low, high = low - 0.5, high + 0.5
        if distribution.kind == "discrete":
            start = min(math.floor(low), int(np.min(samples)))
            end = max(math.ceil(high), int(np.max(samples)))
            x = np.arange(start, end + 1)
            probabilities = np.asarray(distribution.pdf(x))
            counts = np.asarray([(samples == point).mean() for point in x])
            self.pdf_axis.bar(x, counts, width=0.8, color=CYAN, alpha=0.28,
                              label="Sample frequency")
            self.pdf_axis.plot(x, probabilities, "o-", color=CYAN, markersize=4,
                               linewidth=1.6, label="Theoretical PMF")
            self.cdf_axis.step(x, distribution.cdf(x), where="post", color=CYAN,
                               linewidth=2, label="Theoretical CDF")
            empirical = np.searchsorted(np.sort(samples), x, side="right") / samples.size
            self.cdf_axis.step(x, empirical, where="post", color=AMBER,
                               alpha=0.85, linewidth=1.2, label="Empirical CDF")
        else:
            x = np.linspace(low, high, 500)
            visible_samples = samples[(samples >= low) & (samples <= high)]
            counts, edges = np.histogram(visible_samples, bins=55, range=(low, high))
            widths = np.diff(edges)
            self.pdf_axis.bar(
                edges[:-1],
                counts / (samples.size * widths),
                width=widths,
                align="edge",
                color=CYAN,
                alpha=0.22,
                label="Sample density",
            )
            self.pdf_axis.plot(x, distribution.pdf(x), color=CYAN, linewidth=2,
                               label="Theoretical PDF")
            self.cdf_axis.plot(x, distribution.cdf(x), color=CYAN, linewidth=2,
                               label="Theoretical CDF")
            sorted_samples = np.sort(samples)
            empirical = np.searchsorted(sorted_samples, x, side="right") / samples.size
            self.cdf_axis.step(x, empirical, where="post", color=AMBER,
                               alpha=0.75, linewidth=1, label="Empirical CDF")

        for axis, title in ((self.pdf_axis, "PROBABILITY DENSITY / MASS"),
                            (self.cdf_axis, "CUMULATIVE DISTRIBUTION")):
            axis.set_facecolor(CARD)
            axis.set_title(title, loc="left", color=TEXT, fontsize=10, fontweight="bold")
            axis.tick_params(colors=MUTED, labelsize=8)
            axis.grid(color=EDGE, alpha=0.7, linewidth=0.7)
            for spine in axis.spines.values():
                spine.set_color(EDGE)
            axis.legend(facecolor=CARD, edgecolor=EDGE, labelcolor=TEXT, fontsize=8)
        self.pdf_axis.set_ylabel("Density / probability", color=MUTED)
        self.cdf_axis.set_ylabel("Probability", color=MUTED)
        self.cdf_axis.set_xlabel("Random variate x", color=MUTED)
        self.figure.suptitle(
            f"{distribution.name}  //  {selected_method}",
            color=CYAN, fontsize=13, fontweight="bold",
        )
        self.canvas.draw_idle()

    def _plot_multivariate(
        self,
        samples: np.ndarray,
        mean: np.ndarray | None,
        title: str = "MULTIVARIATE NORMAL  //  CHOLESKY TRANSFORMATION",
    ) -> None:
        self.figure.clear()
        self.scatter_axis = self.figure.subplots()
        axis = self.scatter_axis
        sample_count = samples.shape[0]
        point_count = min(sample_count, 10_000)
        indices = np.linspace(0, sample_count - 1, point_count, dtype=np.int64)
        points = axis.scatter(
            samples[indices, 0],
            samples[indices, 1],
            c=samples[indices, 2] if samples.shape[1] > 2 else CYAN,
            cmap="viridis" if samples.shape[1] > 2 else None,
            alpha=0.4,
            s=9,
            edgecolors="none",
            label="Generated samples (first two components)",
        )
        if samples.shape[1] > 2:
            colorbar = self.figure.colorbar(points, ax=axis, pad=0.02)
            colorbar.set_label("Component 3", color=MUTED)
            colorbar.ax.tick_params(colors=MUTED, labelsize=8)
        if mean is not None:
            axis.scatter(
                [mean[0]],
                [mean[1]],
                color=AMBER,
                marker="X",
                s=90,
                label="Theoretical mean",
                zorder=3,
            )
        else:
            axis.text(
                0.02,
                0.98,
                "Theoretical mean is undefined for these parameters.",
                transform=axis.transAxes,
                color=AMBER,
                fontsize=8,
                va="top",
            )
        axis.set_facecolor(CARD)
        axis.set_title(
            "FIRST TWO COMPONENTS",
            loc="left",
            color=TEXT,
            fontsize=10,
            fontweight="bold",
        )
        axis.set_xlabel("Component 1", color=MUTED)
        axis.set_ylabel("Component 2", color=MUTED)
        axis.tick_params(colors=MUTED, labelsize=8)
        axis.grid(color=EDGE, alpha=0.7, linewidth=0.7)
        for spine in axis.spines.values():
            spine.set_color(EDGE)
        axis.legend(facecolor=CARD, edgecolor=EDGE, labelcolor=TEXT, fontsize=8)
        self.figure.suptitle(
            title,
            color=CYAN,
            fontsize=12,
            fontweight="bold",
        )
        self.canvas.draw_idle()

    def _plot_time_series(self, samples: np.ndarray, title: str) -> None:
        self.figure.clear()
        axis = self.figure.subplots()
        sample_count = samples.shape[0]
        indices = np.linspace(
            0, sample_count - 1, min(sample_count, 10_000), dtype=np.int64
        )
        colors = (CYAN, AMBER, "#8c7cff", "#64b5f6")
        for component in range(min(samples.shape[1], len(colors))):
            axis.plot(
                indices,
                samples[indices, component],
                color=colors[component],
                linewidth=0.8,
                label=f"Component {component + 1}",
            )
        axis.set_facecolor(CARD)
        axis.set_title(title, loc="left", color=TEXT, fontsize=10, fontweight="bold")
        axis.set_xlabel("Time step", color=MUTED)
        axis.set_ylabel("State", color=MUTED)
        axis.tick_params(colors=MUTED, labelsize=8)
        axis.grid(color=EDGE, alpha=0.7, linewidth=0.7)
        for spine in axis.spines.values():
            spine.set_color(EDGE)
        axis.legend(facecolor=CARD, edgecolor=EDGE, labelcolor=TEXT, fontsize=8)
        self.figure.suptitle(
            "MULTIVARIATE AR(1) TIME SERIES",
            color=CYAN,
            fontsize=12,
            fontweight="bold",
        )
        self.canvas.draw_idle()

    def _plot_point_process(
        self, points: np.ndarray, dimension: int, side_length: float
    ) -> None:
        self.figure.clear()
        axis = self.figure.subplots()
        point_count = min(points.shape[0], 10_000)
        if point_count:
            indices = np.linspace(
                0, points.shape[0] - 1, point_count, dtype=np.int64
            )
            point_colors: Any = (
                points[indices, 2] if dimension > 2 else CYAN
            )
            scatter = axis.scatter(
                points[indices, 0],
                points[indices, 1],
                c=point_colors,
                cmap="viridis" if dimension > 2 else None,
                alpha=0.65,
                s=12,
                edgecolors="none",
            )
            if dimension > 2:
                colorbar = self.figure.colorbar(scatter, ax=axis, pad=0.02)
                colorbar.set_label("Coordinate 3", color=MUTED)
                colorbar.ax.tick_params(colors=MUTED, labelsize=8)
        else:
            axis.text(
                0.5,
                0.5,
                "No events in this realization set.",
                transform=axis.transAxes,
                color=AMBER,
                ha="center",
                va="center",
            )
        axis.set_xlim(0, side_length)
        axis.set_ylim(0, side_length)
        axis.set_aspect("equal", adjustable="box")
        axis.set_facecolor(CARD)
        axis.set_title(
            "FIRST TWO SPATIAL COORDINATES",
            loc="left",
            color=TEXT,
            fontsize=10,
            fontweight="bold",
        )
        axis.set_xlabel("Coordinate 1", color=MUTED)
        axis.set_ylabel("Coordinate 2", color=MUTED)
        axis.tick_params(colors=MUTED, labelsize=8)
        axis.grid(color=EDGE, alpha=0.7, linewidth=0.7)
        for spine in axis.spines.values():
            spine.set_color(EDGE)
        self.figure.suptitle(
            "HOMOGENEOUS POISSON POINT PROCESS",
            color=CYAN,
            fontsize=12,
            fontweight="bold",
        )
        self.canvas.draw_idle()

    def _plot_category_vectors(
        self,
        proportions: np.ndarray,
        theoretical_mean: np.ndarray,
        title: str,
    ) -> None:
        if proportions.shape[1] == 3:
            self._plot_simplex(
                proportions,
                theoretical_mean,
                f"{title} SAMPLE PROPORTIONS",
                f"{title}  //  SAMPLE VIEW",
            )
            return
        self.figure.clear()
        axis = self.figure.subplots()
        axis.boxplot(
            proportions,
            tick_labels=[f"C{index + 1}" for index in range(proportions.shape[1])],
            patch_artist=True,
            boxprops={"facecolor": CYAN, "alpha": 0.35},
            medianprops={"color": AMBER, "linewidth": 1.5},
            whiskerprops={"color": CYAN},
            capprops={"color": CYAN},
            flierprops={"marker": ".", "markersize": 2, "alpha": 0.2},
        )
        axis.scatter(
            np.arange(1, proportions.shape[1] + 1),
            theoretical_mean,
            color=AMBER,
            marker="X",
            s=55,
            label="Theoretical mean",
            zorder=3,
        )
        axis.set_facecolor(CARD)
        axis.set_title(title + " SAMPLE PROPORTIONS", loc="left", color=TEXT,
                       fontsize=10, fontweight="bold")
        axis.set_xlabel("Category", color=MUTED)
        axis.set_ylabel("Proportion", color=MUTED)
        axis.tick_params(colors=MUTED, labelsize=8)
        axis.grid(axis="y", color=EDGE, alpha=0.7, linewidth=0.7)
        for spine in axis.spines.values():
            spine.set_color(EDGE)
        axis.legend(facecolor=CARD, edgecolor=EDGE, labelcolor=TEXT, fontsize=8)
        self.figure.suptitle(title + "  //  SAMPLE VIEW", color=CYAN,
                             fontsize=12, fontweight="bold")
        self.canvas.draw_idle()

    def _plot_simplex(
        self,
        samples: np.ndarray,
        theoretical_mean: np.ndarray,
        title: str,
        subtitle: str,
    ) -> None:
        self.figure.clear()
        self.scatter_axis = self.figure.subplots()
        axis = self.scatter_axis
        sample_count = samples.shape[0]
        point_count = min(sample_count, 10_000)
        indices = np.linspace(0, sample_count - 1, point_count, dtype=np.int64)
        simplex_height = math.sqrt(3) / 2
        triangle = np.asarray([[0, 0], [1, 0], [0.5, simplex_height], [0, 0]])
        axis.plot(triangle[:, 0], triangle[:, 1], color=EDGE, linewidth=1.5)
        axis.scatter(
            samples[indices, 1] + samples[indices, 2] / 2,
            samples[indices, 2] * simplex_height,
            color=CYAN,
            alpha=0.4,
            s=9,
            edgecolors="none",
            label="Generated samples",
        )
        axis.scatter(
            [theoretical_mean[1] + theoretical_mean[2] / 2],
            [theoretical_mean[2] * simplex_height],
            color=AMBER,
            marker="X",
            s=90,
            label="Theoretical mean",
            zorder=3,
        )
        axis.text(-0.02, -0.05, "P₁ = 1", color=TEXT, ha="right", va="top")
        axis.text(1.02, -0.05, "P₂ = 1", color=TEXT, ha="left", va="top")
        axis.text(0.5, simplex_height + 0.04, "P₃ = 1", color=TEXT, ha="center")
        axis.set_xlim(-0.16, 1.16)
        axis.set_ylim(-0.13, simplex_height + 0.13)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_facecolor(CARD)
        axis.set_title(
            title,
            loc="left",
            color=TEXT,
            fontsize=10,
            fontweight="bold",
        )
        for spine in axis.spines.values():
            spine.set_color(EDGE)
        axis.legend(facecolor=CARD, edgecolor=EDGE, labelcolor=TEXT, fontsize=8)
        self.figure.suptitle(
            subtitle,
            color=CYAN,
            fontsize=12,
            fontweight="bold",
        )
        self.canvas.draw_idle()

    def _plot_dirichlet(self, samples: np.ndarray, theoretical_mean: np.ndarray) -> None:
        self._plot_simplex(
            samples,
            theoretical_mean,
            "DIRICHLET SAMPLE ON THE 3-CATEGORY SIMPLEX",
            "DIRICHLET  //  GAMMA NORMALIZATION",
        )

    def _plot_category_counts(
        self,
        counts: np.ndarray,
        theoretical_proportions: np.ndarray,
        model_name: str,
    ) -> np.ndarray:
        proportions = counts / np.sum(counts, axis=1, keepdims=True)
        self._plot_simplex(
            proportions,
            theoretical_proportions,
            f"{model_name} SAMPLE PROPORTIONS",
            f"{model_name}  //  SAMPLE VIEW",
        )
        return proportions

    def _plot_wishart(
        self,
        samples: np.ndarray,
        theoretical_mean: np.ndarray,
        title: str = "WISHART",
        mean_label: str = "THEORETICAL MEAN νΣ",
    ) -> None:
        self.figure.clear()
        axes = self.figure.subplots(1, 2)
        sample_mean = np.mean(samples, axis=0)
        value_limit = max(
            float(np.max(np.abs(sample_mean))),
            float(np.max(np.abs(theoretical_mean))),
        )
        if value_limit == 0:
            value_limit = 1.0
        for axis, matrix, panel_title in (
            (axes[0], sample_mean, "SAMPLE MEAN MATRIX"),
            (axes[1], theoretical_mean, mean_label),
        ):
            image = axis.imshow(
                matrix, cmap="coolwarm", vmin=-value_limit, vmax=value_limit
            )
            axis.set_title(panel_title, color=TEXT, fontsize=9, fontweight="bold")
            axis.set_xlabel("Column", color=MUTED)
            axis.set_ylabel("Row", color=MUTED)
            axis.tick_params(colors=MUTED, labelsize=7)
            axis.set_xticks(range(matrix.shape[1]))
            axis.set_yticks(range(matrix.shape[0]))
            for row in range(matrix.shape[0]):
                for column in range(matrix.shape[1]):
                    axis.text(column, row, f"{matrix[row, column]:.3g}",
                              ha="center", va="center", color="white", fontsize=7)
        self.figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04)
        self.figure.suptitle(f"{title}  //  MATRIX MEAN",
                             color=CYAN, fontsize=12, fontweight="bold")
        self.canvas.draw_idle()

    def _plot_wishart_convergence(
        self,
        samples: np.ndarray,
        theoretical_mean: np.ndarray,
        title: str = "WISHART",
    ) -> None:
        self.monte_carlo_figure.clear()
        axis = self.monte_carlo_figure.subplots()
        sample_count = samples.shape[0]
        point_count = min(sample_count, 2000)
        trial_counts = np.linspace(1, sample_count, point_count, dtype=np.int64)
        running_means = np.cumsum(samples, axis=0, dtype=np.float64)[trial_counts - 1]
        running_means /= trial_counts[:, None, None]
        errors = np.linalg.norm(running_means - theoretical_mean, axis=(1, 2))
        axis.plot(trial_counts, errors, color=CYAN, linewidth=1.5)
        axis.set_facecolor(CARD)
        axis.set_title("FROBENIUS ERROR OF RUNNING MATRIX MEAN",
                       loc="left", color=TEXT, fontsize=10, fontweight="bold")
        axis.set_xlabel("Number of trials", color=MUTED)
        axis.set_ylabel("Frobenius distance to theoretical mean", color=MUTED)
        axis.tick_params(colors=MUTED, labelsize=8)
        axis.grid(color=EDGE, alpha=0.7, linewidth=0.7)
        for spine in axis.spines.values():
            spine.set_color(EDGE)
        self.monte_carlo_figure.suptitle(f"{title}  //  MONTE CARLO",
                                         color=CYAN, fontsize=13, fontweight="bold")
        self.monte_carlo_canvas.draw_idle()
    def _plot_monte_carlo(
        self,
        distribution: Distribution,
        samples: np.ndarray,
        theoretical_mean: float,
    ) -> None:
        self.monte_carlo_figure.clear()
        self.monte_carlo_axis = self.monte_carlo_figure.subplots()
        axis = self.monte_carlo_axis
        sample_count = samples.size
        point_count = min(sample_count, 2000)
        trial_counts = np.linspace(1, sample_count, point_count, dtype=np.int64)
        cumulative_sums = np.cumsum(samples, dtype=np.float64)
        running_means = cumulative_sums[trial_counts - 1] / trial_counts
        axis.plot(
            trial_counts,
            running_means,
            color=CYAN,
            linewidth=1.5,
            label="Running sample mean",
        )
        if math.isfinite(theoretical_mean):
            axis.axhline(
                theoretical_mean,
                color=AMBER,
                linestyle="--",
                linewidth=1.5,
                label=f"Theoretical mean = {theoretical_mean:.5g}",
            )
        else:
            axis.text(
                0.02,
                0.98,
                "Theoretical mean is undefined or not finite for these parameters.",
                transform=axis.transAxes,
                color=AMBER,
                fontsize=8,
                va="top",
            )

        axis.set_facecolor(CARD)
        axis.set_title(
            "MONTE CARLO MEAN CONVERGENCE",
            loc="left",
            color=TEXT,
            fontsize=10,
            fontweight="bold",
        )
        axis.set_xlabel("Number of trials", color=MUTED)
        axis.set_ylabel("Running sample mean", color=MUTED)
        axis.tick_params(colors=MUTED, labelsize=8)
        axis.grid(color=EDGE, alpha=0.7, linewidth=0.7)
        for spine in axis.spines.values():
            spine.set_color(EDGE)
        axis.legend(facecolor=CARD, edgecolor=EDGE, labelcolor=TEXT, fontsize=8)
        self.monte_carlo_figure.suptitle(
            f"{distribution.name}  //  MONTE CARLO",
            color=CYAN,
            fontsize=13,
            fontweight="bold",
        )
        self.monte_carlo_canvas.draw_idle()

    def _plot_component_convergence(
        self,
        samples: np.ndarray,
        theoretical_mean: np.ndarray | None,
        component_labels: tuple[str, ...],
        model_name: str,
        axis_title: str = "MONTE CARLO MEAN CONVERGENCE",
    ) -> None:
        self.monte_carlo_figure.clear()
        self.monte_carlo_axis = self.monte_carlo_figure.subplots()
        axis = self.monte_carlo_axis
        sample_count = samples.shape[0]
        point_count = min(sample_count, 2000)
        trial_counts = np.linspace(1, sample_count, point_count, dtype=np.int64)
        cumulative_sums = np.cumsum(samples, axis=0, dtype=np.float64)
        running_means = cumulative_sums[trial_counts - 1] / trial_counts[:, None]
        component_colors = (CYAN, "#8c7cff", AMBER, "#64b5f6")
        for index, component in enumerate(component_labels):
            color = component_colors[index % len(component_colors)]
            axis.plot(
                trial_counts,
                running_means[:, index],
                color=color,
                linewidth=1.5,
                label=f"Running mean {component}",
            )
            if theoretical_mean is not None:
                axis.axhline(
                    theoretical_mean[index],
                    color=color,
                    linestyle="--",
                    linewidth=1.2,
                    alpha=0.8,
                    label=(
                        f"Theoretical mean {component} = "
                        f"{theoretical_mean[index]:.5g}"
                    ),
                )
        if theoretical_mean is None:
            axis.text(
                0.02,
                0.98,
                "Theoretical mean is undefined for these parameters.",
                transform=axis.transAxes,
                color=AMBER,
                fontsize=8,
                va="top",
            )
        axis.set_facecolor(CARD)
        axis.set_title(
            axis_title,
            loc="left",
            color=TEXT,
            fontsize=10,
            fontweight="bold",
        )
        axis.set_xlabel("Number of trials", color=MUTED)
        axis.set_ylabel("Running component mean", color=MUTED)
        axis.tick_params(colors=MUTED, labelsize=8)
        axis.grid(color=EDGE, alpha=0.7, linewidth=0.7)
        for spine in axis.spines.values():
            spine.set_color(EDGE)
        axis.legend(
            facecolor=CARD,
            edgecolor=EDGE,
            labelcolor=TEXT,
            fontsize=7,
            ncol=min(len(component_labels), 3),
            loc="upper right",
        )
        self.monte_carlo_figure.suptitle(
            f"{model_name}  //  MONTE CARLO",
            color=CYAN,
            fontsize=13,
            fontweight="bold",
        )
        self.monte_carlo_canvas.draw_idle()

    def _plot_multivariate_monte_carlo(
        self, samples: np.ndarray, theoretical_mean: np.ndarray | None
    ) -> None:
        self._plot_component_convergence(
            samples,
            theoretical_mean,
            ("X", "Y"),
            "2D MULTIVARIATE NORMAL",
        )

    def _plot_dirichlet_monte_carlo(
        self, samples: np.ndarray, theoretical_mean: np.ndarray
    ) -> None:
        self._plot_component_convergence(
            samples,
            theoretical_mean,
            ("P₁", "P₂", "P₃"),
            "DIRICHLET",
            "MONTE CARLO PROPORTION-MEAN CONVERGENCE",
        )

    def _run_univariate_simulation(self) -> None:
        params = {name: float(var.get()) for name, var in self.parameter_vars.items()}
        distribution = build_distribution(self.distribution_var.get(), params)
        self.methods_title.configure(text="METHODS FOR THIS DISTRIBUTION")
        self.methods_summary.configure(
            text="Available: " + "  ·  ".join(available_methods(distribution))
        )
        self.formula_summary.configure(text=distribution_reference(distribution))
        size = int(self.sample_var.get())
        seed = int(self.seed_var.get()) + self.run_count
        samples, method = sample_variates(
            distribution, self.method_var.get(), size, seed
        )
        theoretical_mean, theoretical_std = theoretical_moments(distribution)
        self._plot(distribution, samples, method)
        self._plot_monte_carlo(distribution, samples, theoretical_mean)
        sample_std = (
            f"{np.std(samples, ddof=1):.5g}" if samples.size > 1 else "n/a"
        )
        self.summary.configure(
            text=(f"generator  {method}\n"
                  f"seed used  {seed}\n"
                  f"n          {samples.size:,}\n"
                  f"mean       {np.mean(samples):.5g}  (theory {theoretical_mean:.5g})\n"
                  f"std dev    {sample_std}"
                  f"  (theory {theoretical_std:.5g})\n"
                  f"min / max  {np.min(samples):.5g} / {np.max(samples):.5g}"),
            fg=TEXT,
        )
        self.run_count += 1
        self.status.configure(text=f"GENERATED  //  {method.upper()}", fg=CYAN)

    def _run_multivariate_simulation(self) -> None:
        params = {name: variable.get() for name, variable in
                  self.multivariate_parameter_vars.items()}
        size = int(self.sample_var.get())
        seed = int(self.seed_var.get()) + self.run_count
        self.methods_title.configure(text="GENERATION METHOD")
        family = self.multivariate_family_var.get()
        dimension = int(self.multivariate_dimension_var.get())
        labels = tuple(f"X{index + 1}" for index in range(dimension))
        if family == "Multivariate Normal":
            mean = _parse_vector_input(params["Mean vector"], dimension, "Mean vector")
            covariance = _parse_matrix_input(
                params["Covariance matrix"], dimension, "Covariance matrix"
            )
            samples, method = sample_multivariate_normal(mean, covariance, size, seed)
            self.methods_summary.configure(
                text=f"Cholesky transformation\nZ ~ N(0, I), X = μ + LZ, LLᵀ = Σ\nDimension: {dimension}"
            )
            self.formula_summary.configure(
                text=(
                    "f(x) ∝ |Σ|⁻½ exp(−½(x−μ)ᵀΣ⁻¹(x−μ))\n"
                    f"μ = {np.array2string(mean, precision=4)}\n"
                    f"Σ = {np.array2string(covariance, precision=4)}"
                )
            )
            self._plot_multivariate(samples, mean, "MULTIVARIATE NORMAL")
            self._plot_component_convergence(samples, mean, labels, "MULTIVARIATE NORMAL")
            if size > 1:
                sample_covariance = np.cov(samples, rowvar=False, ddof=1)
                covariance_error = np.linalg.norm(sample_covariance - covariance)
                covariance_summary = f"||sample Cov − Σ||F  {covariance_error:.5g}"
            else:
                covariance_summary = "sample covariance  n/a (n = 1)"
            summary = (
                "mean vector  "
                f"{np.array2string(np.mean(samples, axis=0), precision=5)}\n"
                f"theory       {np.array2string(mean, precision=5)}\n"
                f"{covariance_summary}"
            )
        elif family.startswith("Gaussian copula ("):
            correlation = _parse_matrix_input(
                params["Latent correlation matrix"],
                dimension,
                "Latent correlation matrix",
            )
            marginal = family.removeprefix("Gaussian copula (").removesuffix(" marginals)")
            first_parameter = None
            second_parameter = None
            if marginal == "Gamma":
                first_parameter = _parse_vector_input(
                    params["Shapes (comma-separated)"], dimension, "Gamma shapes"
                )
                second_parameter = _parse_vector_input(
                    params["Scales (comma-separated)"], dimension, "Gamma scales"
                )
                theoretical_mean = first_parameter * second_parameter
            elif marginal == "Beta":
                first_parameter = _parse_vector_input(
                    params["Alpha parameters (comma-separated)"],
                    dimension,
                    "Beta alpha parameters",
                )
                second_parameter = _parse_vector_input(
                    params["Beta parameters (comma-separated)"],
                    dimension,
                    "Beta beta parameters",
                )
                theoretical_mean = first_parameter / (first_parameter + second_parameter)
            else:
                theoretical_mean = np.full(dimension, 0.5)
            samples, method = sample_gaussian_copula(
                correlation, size, seed, marginal.lower(),
                first_parameter, second_parameter,
            )
            self.methods_summary.configure(
                text=(
                    "Gaussian copula\n"
                    "Z ~ N(0,R); Uᵢ=Φ(Zᵢ); transform Uᵢ by each marginal inverse CDF.\n"
                    "R is latent-normal correlation; resulting marginal correlations differ."
                )
            )
            self.formula_summary.configure(
                text=(
                    f"Marginals: {marginal} via inverse CDF\n"
                    "Z ~ N(0,R), Uᵢ=Φ(Zᵢ), Xᵢ=Fᵢ⁻¹(Uᵢ)\n"
                    f"R={np.array2string(correlation, precision=3)}"
                )
            )
            self._plot_multivariate(
                samples, theoretical_mean, f"GAUSSIAN COPULA // {marginal.upper()} MARGINALS"
            )
            self._plot_component_convergence(
                samples, theoretical_mean, labels, f"GAUSSIAN COPULA // {marginal.upper()}"
            )
            summary = (
                "mean vector  "
                f"{np.array2string(np.mean(samples, axis=0), precision=5)}\n"
                "theory       "
                f"{np.array2string(theoretical_mean, precision=5)}\n"
                "dependence   specified on latent normal scale"
            )
        elif family == "Bivariate discrete joint PMF":
            probabilities = _parse_flexible_matrix_input(
                params["Joint probability matrix"], "Joint probability matrix"
            )
            samples, theoretical_mean, method = sample_bivariate_discrete(
                probabilities, size, seed
            )
            self.methods_summary.configure(
                text="Direct sampling from the configured bivariate joint PMF."
            )
            self.formula_summary.configure(
                text=(
                    "P(X=i,Y=j)=pᵢⱼ;  ΣᵢΣⱼpᵢⱼ=1\n"
                    "Category indices start at zero.\n"
                    f"p={np.array2string(probabilities, precision=3)}"
                )
            )
            self._plot_multivariate(samples, theoretical_mean, "BIVARIATE DISCRETE JOINT PMF")
            self._plot_component_convergence(
                samples, theoretical_mean, ("X1", "X2"), "BIVARIATE DISCRETE JOINT PMF"
            )
            summary = (
                "mean category indices  "
                f"{np.array2string(np.mean(samples, axis=0), precision=5)}\n"
                "theory                 "
                f"{np.array2string(theoretical_mean, precision=5)}"
            )
        elif family == "Contingency table":
            row_margins = _parse_flexible_vector_input(
                params["Row margins (comma-separated)"], "Row margins"
            )
            column_margins = _parse_flexible_vector_input(
                params["Column margins (comma-separated)"], "Column margins"
            )
            samples, method = sample_contingency_tables(
                row_margins, column_margins, size, seed
            )
            row_margins = np.asarray(
                [_whole_number(value, "Row margin") for value in row_margins]
            )
            column_margins = np.asarray(
                [_whole_number(value, "Column margin") for value in column_margins]
            )
            grand_total = sum(int(value) for value in row_margins)
            theoretical_mean = np.outer(row_margins, column_margins) / grand_total
            self.methods_summary.configure(
                text=(
                    "Patefield fixed-margin sampling\n"
                    "Each generated R×C table preserves the configured margins."
                )
            )
            self.formula_summary.configure(
                text=(
                    "P(T) ∝ ∏ᵢⱼ 1/tᵢⱼ! for fixed row and column margins\n"
                    f"Row margins={row_margins}; column margins={column_margins}\n"
                    "E[Tᵢⱼ] = rowᵢ·columnⱼ / grand total"
                )
            )
            self._plot_wishart(
                samples, theoretical_mean, "R×C CONTINGENCY TABLE", "THEORETICAL CELL MEANS"
            )
            self._plot_wishart_convergence(
                samples, theoretical_mean, "R×C CONTINGENCY TABLE"
            )
            sample_mean = np.mean(samples, axis=0)
            summary = (
                f"row margin error     {np.max(np.abs(sample_mean.sum(axis=1) - row_margins)):.5g}\n"
                f"column margin error  {np.max(np.abs(sample_mean.sum(axis=0) - column_margins)):.5g}\n"
                "mean table converges to the fixed-margin expected counts"
            )
        elif family in ("Dirichlet", "Dirichlet-multinomial"):
            concentration_label = "Concentrations α (comma-separated)"
            concentrations = _parse_vector_input(
                params[concentration_label], dimension, "Concentrations"
            )
            alpha_total = float(np.sum(concentrations))
            theoretical_proportions = concentrations / alpha_total
            if family == "Dirichlet":
                samples, method = sample_dirichlet(concentrations, size, seed)
                display_samples = samples
                expected_counts = None
                self.methods_summary.configure(
                    text="Gamma normalization\nYᵢ ~ Gamma(αᵢ, 1); Pᵢ = Yᵢ / ΣⱼYⱼ"
                )
                self.formula_summary.configure(
                    text=(
                        "f(p) = Γ(α₀)/∏Γ(αᵢ) · ∏pᵢ^(αᵢ−1)\n"
                        "pᵢ > 0,  Σpᵢ = 1\n"
                        f"α = {np.array2string(concentrations, precision=4)}, "
                        f"α₀={alpha_total:g}"
                    )
                )
            else:
                trials = _whole_number(params["Trials per vector"], "Trials per vector")
                samples, method = sample_dirichlet_multinomial(
                    concentrations, trials, size, seed
                )
                display_samples = samples / trials
                expected_counts = trials * theoretical_proportions
                self.methods_summary.configure(
                    text=(
                        "Dirichlet–multinomial compound sampling\n"
                        "P ~ Dirichlet(α), X | P ~ Multinomial(n, P)"
                    )
                )
                self.formula_summary.configure(
                    text=(
                        "P(X=x) = n! Γ(α₀)/Γ(α₀+n) "
                        "∏ Γ(αᵢ+xᵢ)/(xᵢ!Γ(αᵢ))\n"
                        f"n={trials}, α={np.array2string(concentrations, precision=4)}\n"
                        f"E[Xᵢ] = nαᵢ/α₀; α₀={alpha_total:g}"
                    )
                )
            self._plot_category_vectors(
                display_samples, theoretical_proportions, family.upper()
            )
            self._plot_component_convergence(
                display_samples,
                theoretical_proportions,
                tuple(f"P{index + 1}" for index in range(dimension)),
                family.upper(),
                "MONTE CARLO PROPORTION-MEAN CONVERGENCE",
            )
            sample_mean = np.mean(samples, axis=0)
            if expected_counts is None:
                summary = (
                    "mean proportions  "
                    f"{np.array2string(sample_mean, precision=5)}\n"
                    "theory             "
                    f"{np.array2string(theoretical_proportions, precision=5)}"
                )
            else:
                summary = (
                    "mean counts  "
                    f"{np.array2string(sample_mean, precision=5)}\n"
                    "theory       "
                    f"{np.array2string(expected_counts, precision=5)}"
                )
        elif family == "Multinomial":
            trials = _whole_number(params["Trials per vector"], "Trials per vector")
            probabilities = _parse_vector_input(
                params["Probabilities (comma-separated)"], dimension, "Probabilities"
            )
            samples, method = sample_multinomial(probabilities, trials, size, seed)
            proportions = samples / trials
            self.methods_summary.configure(
                text="Direct multinomial sampling\nCounts sum to the configured trials."
            )
            self.formula_summary.configure(
                text=(
                    "P(X=x) = n!∏pᵢˣⁱ/∏xᵢ!\nΣxᵢ=n,  Σpᵢ=1\n"
                    f"n={trials}, p={np.array2string(probabilities, precision=4)}"
                )
            )
            self._plot_category_vectors(proportions, probabilities, "MULTINOMIAL")
            self._plot_component_convergence(
                proportions, probabilities,
                tuple(f"P{index + 1}" for index in range(dimension)),
                "MULTINOMIAL", "MONTE CARLO PROPORTION-MEAN CONVERGENCE",
            )
            sample_mean = np.mean(samples, axis=0)
            summary = (
                "mean counts  "
                f"{np.array2string(sample_mean, precision=5)}\n"
                "theory       "
                f"{np.array2string(trials * probabilities, precision=5)}"
            )
        elif family == "Kibble multivariate gamma":
            shape = float(params["Shape α"])
            correlation = float(params["Correlation ρ"])
            scale = float(params["Scale θ"])
            samples, theoretical_mean, theoretical_covariance, method = (
                sample_kibble_multivariate_gamma(
                    shape, correlation, scale, dimension, size, seed
                )
            )
            self.methods_summary.configure(
                text=(
                    "Negative-binomial gamma mixture\n"
                    "N~NegBin(α,1−ρ); Xᵢ|N iid Gamma(α+N, θ(1−ρ))."
                )
            )
            self.formula_summary.configure(
                text=(
                    "Each marginal is Gamma(α,θ); Corr(Xᵢ,Xⱼ)=ρ for i≠j\n"
                    f"α={shape:g}, ρ={correlation:g}, θ={scale:g}"
                )
            )
            self._plot_multivariate(
                samples, theoretical_mean, "KIBBLE MULTIVARIATE GAMMA"
            )
            self._plot_component_convergence(
                samples, theoretical_mean, labels, "KIBBLE MULTIVARIATE GAMMA"
            )
            sample_mean = np.mean(samples, axis=0)
            sample_covariance = np.cov(samples, rowvar=False, ddof=1)
            summary = (
                f"||sample mean − theory||₂  "
                f"{np.linalg.norm(sample_mean - theoretical_mean):.5g}\n"
                f"||sample Cov − theory||F  "
                f"{np.linalg.norm(sample_covariance - theoretical_covariance):.5g}"
            )
        elif family == "Multivariate gamma (common shock)":
            common_shape = float(params["Common shape α₀"])
            independent_shapes = _parse_vector_input(
                params["Independent shapes αᵢ (comma-separated)"],
                dimension,
                "Independent gamma shapes",
            )
            scale = float(params["Scale"])
            samples, theoretical_mean, theoretical_covariance, method = (
                sample_multivariate_gamma(
                    common_shape, independent_shapes, scale, size, seed
                )
            )
            self.methods_summary.configure(
                text=(
                    "Shared gamma component plus independent gammas\n"
                    "Xᵢ = U + Vᵢ; U~Gamma(α₀,θ), Vᵢ~Gamma(αᵢ,θ)."
                )
            )
            self.formula_summary.configure(
                text=(
                    "E[Xᵢ]=θ(α₀+αᵢ); Cov(Xᵢ,Xⱼ)=θ²α₀ for i≠j\n"
                    f"α₀={common_shape:g}, θ={scale:g}\n"
                    f"α={np.array2string(independent_shapes, precision=3)}"
                )
            )
            self._plot_multivariate(
                samples, theoretical_mean, "MULTIVARIATE GAMMA // COMMON SHOCK"
            )
            self._plot_component_convergence(
                samples, theoretical_mean, labels, "MULTIVARIATE GAMMA"
            )
            sample_mean = np.mean(samples, axis=0)
            sample_covariance = np.cov(samples, rowvar=False, ddof=1)
            summary = (
                f"||sample mean − theory||₂  "
                f"{np.linalg.norm(sample_mean - theoretical_mean):.5g}\n"
                f"||sample Cov − theory||F  "
                f"{np.linalg.norm(sample_covariance - theoretical_covariance):.5g}"
            )
        elif family == "Multivariate beta type II":
            numerator_shapes = _parse_vector_input(
                params["Numerator shapes αᵢ (comma-separated)"],
                dimension,
                "Numerator shapes",
            )
            denominator_shape = float(params["Shared denominator shape β"])
            samples, theoretical_mean, method = sample_multivariate_beta_ii(
                numerator_shapes, denominator_shape, size, seed
            )
            self.methods_summary.configure(
                text=(
                    "Independent gamma numerators over a shared gamma denominator\n"
                    "Xᵢ=Gᵢ/G₀, Gᵢ~Gamma(αᵢ,1), G₀~Gamma(β,1)."
                )
            )
            self.formula_summary.configure(
                text=(
                    "f(x) ∝ ∏xᵢ^(αᵢ−1) (1+Σxᵢ)^−(β+Σαᵢ), xᵢ>0\n"
                    f"α={np.array2string(numerator_shapes, precision=3)}, β={denominator_shape:g}\n"
                    "E[Xᵢ]=αᵢ/(β−1) when β>1."
                )
            )
            self._plot_multivariate(
                samples, theoretical_mean, "MULTIVARIATE BETA TYPE II"
            )
            self._plot_component_convergence(
                samples, theoretical_mean, labels, "MULTIVARIATE BETA TYPE II"
            )
            sample_mean = np.mean(samples, axis=0)
            summary = (
                "sample mean  "
                f"{np.array2string(sample_mean, precision=5)}\n"
                + (
                    "mean undefined for β ≤ 1"
                    if theoretical_mean is None
                    else f"theory       {np.array2string(theoretical_mean, precision=5)}"
                )
            )
        elif family == "Multivariate AR(1) time series":
            transition = _parse_matrix_input(
                params["Transition matrix A"], dimension, "Transition matrix"
            )
            innovation_covariance = _parse_matrix_input(
                params["Innovation covariance Q"],
                dimension,
                "Innovation covariance",
            )
            samples, stationary_covariance, method = sample_multivariate_ar1(
                transition, innovation_covariance, size, seed
            )
            theoretical_mean = np.zeros(dimension)
            self.methods_summary.configure(
                text=(
                    "Stationary Gaussian initialization and AR(1) recursion\n"
                    "Xₜ = A Xₜ₋₁ + εₜ; εₜ~N(0,Q)."
                )
            )
            self.formula_summary.configure(
                text=(
                    "Γ = AΓAᵀ + Q; spectral radius(A)<1\n"
                    f"A={np.array2string(transition, precision=3)}\n"
                    f"Q={np.array2string(innovation_covariance, precision=3)}\n"
                    f"Γ={np.array2string(stationary_covariance, precision=3)}"
                )
            )
            self._plot_time_series(samples, "FIRST FOUR COMPONENTS")
            self._plot_component_convergence(
                samples, theoretical_mean, labels, "MULTIVARIATE AR(1) TIME SERIES"
            )
            sample_mean = np.mean(samples, axis=0)
            sample_covariance = np.cov(samples, rowvar=False, ddof=1)
            summary = (
                f"sample mean  {np.array2string(sample_mean, precision=5)}\n"
                f"||sample Cov − stationary Cov||F  "
                f"{np.linalg.norm(sample_covariance - stationary_covariance):.5g}"
            )
        elif family == "Multivariate Student t":
            degrees_freedom = float(params["Degrees of freedom"])
            mean = _parse_vector_input(params["Mean vector"], dimension, "Mean vector")
            scale = _parse_matrix_input(params["Scale matrix"], dimension, "Scale matrix")
            samples, method = sample_multivariate_student_t(
                mean, scale, degrees_freedom, size, seed
            )
            theoretical_mean = mean if degrees_freedom > 1 else None
            self.methods_summary.configure(
                text=(
                    "Normal–chi-square scale mixture\n"
                    "X = μ + Z/√(V/ν),  Z~N(0,Σ), V~χ²(ν)"
                )
            )
            self.formula_summary.configure(
                text=(
                    "f(x) ∝ |Σ|⁻½[1+q/ν]^−((ν+d)/2)\n"
                    f"d={dimension}, ν={degrees_freedom:g}\n"
                    f"μ={np.array2string(mean, precision=4)}\n"
                    f"Σ={np.array2string(scale, precision=4)}\n"
                    "Σ is the scale matrix; Cov=νΣ/(ν−2) if ν>2."
                )
            )
            self._plot_multivariate(samples, theoretical_mean,
                                    "MULTIVARIATE STUDENT T  //  SCALE MIXTURE")
            self._plot_component_convergence(
                samples, theoretical_mean, labels, "MULTIVARIATE STUDENT T"
            )
            sample_mean = np.mean(samples, axis=0)
            mean_summary = (
                "mean undefined for ν ≤ 1"
                if theoretical_mean is None
                else (
                    f"sample mean {np.array2string(sample_mean, precision=5)}\n"
                    f"theory       {np.array2string(mean, precision=5)}"
                )
            )
            if degrees_freedom > 2 and size > 1:
                sample_covariance = np.cov(samples, rowvar=False, ddof=1)
                theoretical_covariance = (
                    degrees_freedom / (degrees_freedom - 2) * scale
                )
                covariance_summary = (
                    "||sample Cov − νΣ/(ν−2)||F  "
                    f"{np.linalg.norm(sample_covariance - theoretical_covariance):.5g}"
                )
            else:
                covariance_summary = "theoretical covariance undefined for ν ≤ 2"
            summary = f"{mean_summary}\n{covariance_summary}"
        elif family == "Wishart":
            degrees_freedom = float(params["Degrees of freedom"])
            scale = _parse_matrix_input(params["Scale matrix"], dimension, "Scale matrix")
            samples, method = sample_wishart(scale, degrees_freedom, size, seed)
            theoretical_mean = degrees_freedom * scale
            self.methods_summary.configure(
                text="Bartlett decomposition\nW = LAAᵀLᵀ, LLᵀ=Σ; E[W]=νΣ"
            )
            self.formula_summary.configure(
                text=(
                    "f(W) ∝ |W|^((ν−d−1)/2) exp(−tr(Σ⁻¹W)/2)\n"
                    f"W positive definite; ν>d−1; d={dimension}\n"
                    f"ν={degrees_freedom:g}, Σ={np.array2string(scale, precision=4)}"
                )
            )
            self._plot_wishart(samples, theoretical_mean)
            self._plot_wishart_convergence(samples, theoretical_mean)
            sample_mean = np.mean(samples, axis=0)
            summary = (
                f"||sample mean − νΣ||F  "
                f"{np.linalg.norm(sample_mean - theoretical_mean):.5g}\n"
                f"trace(sample mean)    {np.trace(sample_mean):.5g}\n"
                f"trace(theory)          {np.trace(theoretical_mean):.5g}"
            )
        elif family == "Noncentral Wishart":
            degrees_freedom = float(params["Degrees of freedom"])
            scale = _parse_matrix_input(params["Scale matrix"], dimension, "Scale matrix")
            noncentrality = _parse_matrix_input(
                params["Mean-shift Gram matrix Ω"],
                dimension,
                "Mean-shift Gram matrix",
            )
            samples, method = sample_noncentral_wishart(
                scale, noncentrality, degrees_freedom, size, seed
            )
            theoretical_mean = degrees_freedom * scale + noncentrality
            self.methods_summary.configure(
                text=(
                    "Noncentral Wishart normal-matrix construction\n"
                    "W = XᵀX, rows of X are N(μᵢ,Σ), MᵀM = Ω (the mean-shift Gram matrix)."
                )
            )
            self.formula_summary.configure(
                text=(
                    "W=XᵀX; E[W]=νΣ+Ω, where Ω=MᵀM\n"
                    f"d={dimension}, integer ν={degrees_freedom:g}\n"
                    f"Σ={np.array2string(scale, precision=3)}\n"
                    f"Ω={np.array2string(noncentrality, precision=3)}"
                )
            )
            self._plot_wishart(
                samples, theoretical_mean, "NONCENTRAL WISHART", "THEORETICAL MEAN νΣ+Ω"
            )
            self._plot_wishart_convergence(samples, theoretical_mean, "NONCENTRAL WISHART")
            sample_mean = np.mean(samples, axis=0)
            summary = (
                f"||sample mean − (νΣ+Ω)||F  "
                f"{np.linalg.norm(sample_mean - theoretical_mean):.5g}\n"
                f"trace(sample mean)           {np.trace(sample_mean):.5g}\n"
                f"trace(theory)                 {np.trace(theoretical_mean):.5g}"
            )
        elif family == "Random correlation matrix":
            degrees_freedom = float(params["Degrees of freedom"])
            samples, method = sample_random_correlation_matrices(
                dimension, degrees_freedom, size, seed
            )
            theoretical_mean = np.eye(dimension)
            self.methods_summary.configure(
                text=(
                    "Wishart normalization\n"
                    "W ~ Wishart(I,ν); Rᵢⱼ=Wᵢⱼ/√(WᵢᵢWⱼⱼ)."
                )
            )
            self.formula_summary.configure(
                text=(
                    "Rᵢⱼ = Wᵢⱼ / √(WᵢᵢWⱼⱼ),  W ~ W_d(I,ν)\n"
                    f"d={dimension}, ν>{dimension - 1}\n"
                    "Diagonal entries are 1; off-diagonal means are 0."
                )
            )
            self._plot_wishart(
                samples, theoretical_mean, "RANDOM CORRELATION MATRIX", "THEORETICAL MEAN I"
            )
            self._plot_wishart_convergence(
                samples, theoretical_mean, "RANDOM CORRELATION MATRIX"
            )
            sample_mean = np.mean(samples, axis=0)
            summary = (
                f"||sample mean − I||F  {np.linalg.norm(sample_mean - theoretical_mean):.5g}\n"
                f"mean diagonal         {np.mean(np.diagonal(samples, axis1=1, axis2=2)):.5g}\n"
                f"mean off-diagonal     {np.mean(sample_mean[~np.eye(dimension, dtype=bool)]):.5g}"
            )
        elif family == "Sample covariance matrix":
            observations = float(params["Sample size"])
            covariance = _parse_matrix_input(
                params["Population covariance matrix"],
                dimension,
                "Population covariance matrix",
            )
            samples, method = sample_covariance_matrices(
                covariance, observations, size, seed
            )
            theoretical_mean = covariance
            self.methods_summary.configure(
                text=(
                    "Normal-sample covariance generation\n"
                    "(n−1)S ~ Wishart(Σ,n−1); E[S]=Σ."
                )
            )
            self.formula_summary.configure(
                text=(
                    "S=(1/(n−1)) Σᵢ(Xᵢ−X̄)(Xᵢ−X̄)ᵀ\n"
                    f"n={observations:g}, d={dimension}, n>d\n"
                    f"Σ={np.array2string(covariance, precision=3)}"
                )
            )
            self._plot_wishart(
                samples, theoretical_mean, "SAMPLE COVARIANCE MATRIX", "POPULATION COVARIANCE Σ"
            )
            self._plot_wishart_convergence(
                samples, theoretical_mean, "SAMPLE COVARIANCE MATRIX"
            )
            sample_mean = np.mean(samples, axis=0)
            summary = (
                f"||mean(S) − Σ||F  {np.linalg.norm(sample_mean - covariance):.5g}\n"
                f"trace(mean(S))      {np.trace(sample_mean):.5g}\n"
                f"trace(Σ)             {np.trace(covariance):.5g}"
            )
        elif family == "Multivariate hypergeometric":
            population_values = _parse_vector_input(
                params["Population counts (comma-separated)"],
                dimension,
                "Population counts",
            )
            population = np.asarray(
                [_whole_number(value, "Population count") for value in population_values],
                dtype=np.int64,
            )
            draws = _whole_number(params["Draw size"], "Draw size")
            samples, method = sample_multivariate_hypergeometric(
                population, draws, size, seed
            )
            theoretical_proportions = population / np.sum(population)
            proportions = samples / draws
            self.methods_summary.configure(
                text="Sampling without replacement\nEach sample has the configured draw size."
            )
            self.formula_summary.configure(
                text=(
                    "P(X=x) = ∏C(Mᵢ,xᵢ)/C(M,n)\nΣxᵢ=n, M=ΣMᵢ\n"
                    f"M={np.array2string(population)}, n={draws}"
                )
            )
            self._plot_category_vectors(
                proportions, theoretical_proportions, "MULTIVARIATE HYPERGEOMETRIC"
            )
            self._plot_component_convergence(
                proportions,
                theoretical_proportions,
                tuple(f"P{index + 1}" for index in range(dimension)),
                "MULTIVARIATE HYPERGEOMETRIC",
                "MONTE CARLO PROPORTION-MEAN CONVERGENCE",
            )
            sample_mean = np.mean(samples, axis=0)
            expected_counts = draws * theoretical_proportions
            summary = (
                "mean counts  "
                f"{np.array2string(sample_mean, precision=5)}\n"
                "theory       "
                f"{np.array2string(expected_counts, precision=5)}"
            )
        elif family == "Uniform order statistics":
            samples, theoretical_mean, method = sample_uniform_order_statistics(
                dimension, size, seed
            )
            self.methods_summary.configure(
                text=(
                    "Sort d independent Uniform(0,1) variates in each trial\n"
                    "The resulting vector is the complete set of order statistics."
                )
            )
            self.formula_summary.configure(
                text=(
                    "f(u₁,…,u_d)=d! for 0<u₁<…<u_d<1\n"
                    "E[U₍ᵢ₎]=i/(d+1); adjacent spacings are Dirichlet(1,…,1)."
                )
            )
            self._plot_category_vectors(
                samples, theoretical_mean, "UNIFORM ORDER STATISTICS"
            )
            self._plot_component_convergence(
                samples, theoretical_mean, labels, "UNIFORM ORDER STATISTICS"
            )
            summary = (
                "sample order-statistic means  "
                f"{np.array2string(np.mean(samples, axis=0), precision=5)}\n"
                "theory                         "
                f"{np.array2string(theoretical_mean, precision=5)}"
            )
        elif family == "Random permutation":
            samples, theoretical_mean, method = sample_random_permutations(
                dimension, size, seed
            )
            self.methods_summary.configure(
                text="Uniform random permutation of 1,…,d using random-key ordering."
            )
            self.formula_summary.configure(
                text=(
                    "Each of the d! permutations has probability 1/d!\n"
                    "Each position has mean (d+1)/2; each row contains every rank once."
                )
            )
            self._plot_category_vectors(
                samples, theoretical_mean, "UNIFORM RANDOM PERMUTATIONS"
            )
            self._plot_component_convergence(
                samples, theoretical_mean, labels, "UNIFORM RANDOM PERMUTATIONS"
            )
            summary = (
                "mean position values  "
                f"{np.array2string(np.mean(samples, axis=0), precision=5)}\n"
                "theory                 "
                f"{np.array2string(theoretical_mean, precision=5)}"
            )
        elif family in {"Uniform points in a ball", "Uniform points on a sphere"}:
            if family == "Uniform points in a ball":
                samples, method = sample_uniform_ball(dimension, size, seed)
                radius_description = "0 ≤ ||X|| ≤ 1"
                covariance_factor = 1 / (dimension + 2)
            else:
                samples, method = sample_uniform_sphere(dimension, size, seed)
                radius_description = "||X|| = 1"
                covariance_factor = 1 / dimension
            theoretical_mean = np.zeros(dimension)
            self.methods_summary.configure(
                text=(
                    "Normalized Gaussian direction; "
                    + (
                        "radius raised from U to the power 1/d."
                        if family == "Uniform points in a ball"
                        else "all samples have unit radius."
                    )
                )
            )
            self.formula_summary.configure(
                text=(
                    f"{radius_description}; E[X]=0; Cov(X)=I/{1 / covariance_factor:g}\n"
                    "A normalized isotropic Gaussian gives a uniform direction."
                )
            )
            self._plot_multivariate(samples, theoretical_mean, family.upper())
            self._plot_component_convergence(
                samples, theoretical_mean, labels, family.upper()
            )
            summary = (
                f"mean vector  {np.array2string(np.mean(samples, axis=0), precision=5)}\n"
                f"mean squared radius  {np.mean(np.sum(samples**2, axis=1)):.5g}\n"
                f"theory mean squared radius  "
                f"{1 if family == 'Uniform points on a sphere' else dimension / (dimension + 2):.5g}"
            )
        elif family == "Homogeneous Poisson point process":
            intensity = float(params["Intensity per unit volume λ"])
            side_length = float(params["Region side length"])
            counts, points, method = sample_homogeneous_poisson_point_process(
                dimension, intensity, side_length, size, seed
            )
            expected_count = intensity * side_length**dimension
            self.methods_summary.configure(
                text=(
                    "Poisson count per independent region; event locations uniform\n"
                    "N~Poisson(λV), locations|N iid Uniform on the d-cube."
                )
            )
            self.formula_summary.configure(
                text=(
                    "N(A)~Poisson(λ|A|); disjoint-region counts are independent\n"
                    f"λ={intensity:g}, side={side_length:g}, d={dimension}\n"
                    f"E[N]=λ·sideᵈ={expected_count:g}; total displayed events={len(points):,}"
                )
            )
            self._plot_point_process(points, dimension, side_length)
            self._plot_component_convergence(
                counts[:, None],
                np.asarray([expected_count]),
                ("Events",),
                "HOMOGENEOUS POISSON POINT PROCESS",
                "MONTE CARLO MEAN EVENT-COUNT CONVERGENCE",
            )
            summary = (
                f"mean event count  {np.mean(counts):.5g}\n"
                f"theory            {expected_count:.5g}\n"
                f"total events       {len(points):,}"
            )
        else:
            raise ValueError(f"Unknown multivariate distribution: {family}")
        self.summary.configure(
            text=(f"generator  {method}\n"
                  f"seed used  {seed}\n"
                  f"n          {size:,}\n"
                  f"{summary}"),
            fg=TEXT,
        )
        self.run_count += 1
        self.status.configure(text=f"GENERATED  //  {method.upper()}", fg=CYAN)

    def run_simulation(self) -> None:
        try:
            multivariate = self.mode == "multivariate"
            if self.mode == "both":
                multivariate = self.model_tabs.index("current") == 1
            if multivariate:
                self._run_multivariate_simulation()
            else:
                self._run_univariate_simulation()
        except (ValueError, OverflowError, FloatingPointError) as error:
            self.status.configure(text="INPUT ERROR", fg=RED)
            self.summary.configure(text=str(error), fg=RED)
            self.figure.clear()
            self.pdf_axis, self.cdf_axis = self.figure.subplots(2, 1)
            self.canvas.draw_idle()
            self.monte_carlo_figure.clear()
            self.monte_carlo_axis = self.monte_carlo_figure.subplots()
            self.monte_carlo_canvas.draw_idle()


def main(mode: str = "both") -> None:
    matplotlib.use("TkAgg")
    root = tk.Tk()
    RandomVariateLab(root, mode)
    root.mainloop()


if __name__ == "__main__":
    main()
