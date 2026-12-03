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
from scipy import stats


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
    "Bernoulli": ("discrete", (("Probability", 0.35),)),
    "Binomial": ("discrete", (("Trials", 10), ("Probability", 0.35))),
    "Geometric": ("discrete", (("Probability", 0.35),)),
    "Poisson": ("discrete", (("Rate", 4),)),
    "Negative binomial": ("discrete", (("Successes", 5), ("Probability", 0.5))),
    "Discrete uniform": ("discrete", (("Low", 0), ("High", 10))),
    "Normal mixture": (
        "continuous",
        (("Weight 1", 0.5), ("Mean 1", -2), ("Std dev 1", 0.7),
         ("Mean 2", 2), ("Std dev 2", 0.7)),
    ),
}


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
        return self.frozen.pmf(x) if self.kind == "discrete" else self.frozen.pdf(x)

    def cdf(self, x: Any) -> Any:
        if self.is_mixture:
            p = self.parameters
            return (
                p["Weight 1"] * stats.norm.cdf(x, p["Mean 1"], p["Std dev 1"])
                + (1 - p["Weight 1"])
                * stats.norm.cdf(x, p["Mean 2"], p["Std dev 2"])
            )
        return self.frozen.cdf(x)

    def ppf(self, probability: Any) -> Any:
        if not self.is_mixture:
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
        if self.is_mixture:
            return -math.inf, math.inf
        return self.frozen.support()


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
    elif name == "Normal mixture":
        _probability(p["Weight 1"])
        positive("Std dev 1", "Std dev 2")
    return Distribution(name, kind, dict(p), frozen)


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
        else:
            selected = "Inverse transform"
    if selected == "Special transformation":
        if distribution.name == "Normal":
            selected = "Box-Muller"
        elif distribution.name in {"Gamma", "Chi-square"}:
            selected = "Marsaglia-Tsang"
        else:
            raise ValueError(
                "Special transformations are available for Normal, Gamma, and Chi-square."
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
    else:
        raise ValueError(f"Unknown generation method: {selected}")
    return np.asarray(samples), selected


def available_methods(distribution: Distribution) -> tuple[str, ...]:
    methods = ["Inverse transform"]
    if distribution.is_mixture:
        methods.append("Composition (mixture)")
    if distribution.name == "Normal":
        methods.extend(("Box-Muller", "Special transformation"))
    elif distribution.name in {"Gamma", "Chi-square"}:
        methods.extend(("Marsaglia-Tsang", "Special transformation"))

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
    "Bernoulli": "P(X=k) = p^k(1−p)^(1−k),  k ∈ {0,1}",
    "Binomial": "P(X=k) = C(n,k) p^k(1−p)^(n−k),  k=0,…,n",
    "Geometric": "P(X=k) = p(1−p)^(k−1),  k=1,2,…",
    "Poisson": "P(X=k) = exp(−λ) λ^k / k!,  k=0,1,…",
    "Negative binomial": (
        "P(X=k) = C(k+r−1,k) p^r(1−p)^k,  k=0,1,…"
    ),
    "Discrete uniform": "P(X=k) = 1/(b−a+1),  k=a,…,b",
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
    "Bernoulli": (("Probability", "p"),),
    "Binomial": (("Trials", "n"), ("Probability", "p")),
    "Geometric": (("Probability", "p"),),
    "Poisson": (("Rate", "λ"),),
    "Negative binomial": (("Successes", "r"), ("Probability", "p")),
    "Discrete uniform": (("Low", "a"), ("High", "b")),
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
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Random Variate Lab // Simulation Workbench")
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

        self.distribution_var = tk.StringVar(value="Normal")
        self.method_var = tk.StringVar(value="Automatic")
        self._combo(controls, "DISTRIBUTION", self.distribution_var, tuple(DISTRIBUTIONS),
                    self._distribution_changed)
        self.method_combo = self._combo(
            controls, "GENERATION METHOD", self.method_var, METHODS, self._method_changed
        )

        self.parameter_frame = tk.Frame(controls, bg=CARD)
        self.parameter_frame.pack(fill="x", padx=16, pady=(2, 2))
        self._make_parameters()
        self._refresh_method_choices()

        self.sample_var = tk.StringVar(value="5000")
        self.seed_var = tk.StringVar(value="42")
        self._entry(controls, "SAMPLE SIZE", self.sample_var)
        self._entry(controls, "START SEED (increments each run)", self.seed_var)

        tk.Button(controls, text="GENERATE  //  RUN", command=self.run_simulation,
                  bg=CYAN, fg=BG, activebackground="#8af5d5", relief="flat",
                  font=("Segoe UI", 10, "bold"), cursor="hand2").pack(
                      fill="x", padx=16, pady=(5, 6), ipady=2
                  )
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
        self.details_tabs = ttk.Notebook(controls, style="RV.TNotebook")
        self.details_tabs.pack(fill="both", expand=True, padx=10, pady=(2, 8))
        self.generation_tab = tk.Frame(self.details_tabs, bg=CARD)
        self.formula_tab = tk.Frame(self.details_tabs, bg=CARD)
        self.details_tabs.add(self.generation_tab, text="GENERATION & VALUES")
        self.details_tabs.add(self.formula_tab, text="DISTRIBUTION FORMULA")

        tk.Label(self.generation_tab, text="METHODS FOR THIS DISTRIBUTION",
                 fg=MUTED, bg=CARD, font=("Segoe UI", 9, "bold")).pack(
                     anchor="w", padx=10, pady=(9, 4)
                 )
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
        self.plot_tabs.add(self.distribution_plot_tab, text="DISTRIBUTION")
        self.plot_tabs.add(self.monte_carlo_tab, text="MONTE CARLO")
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

    def _distribution_changed(self, _event: Any = None) -> None:
        self._make_parameters()
        self._refresh_method_choices()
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

    def run_simulation(self) -> None:
        try:
            params = {name: float(var.get()) for name, var in self.parameter_vars.items()}
            distribution = build_distribution(self.distribution_var.get(), params)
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
        except (ValueError, OverflowError, FloatingPointError) as error:
            self.status.configure(text="INPUT ERROR", fg=RED)
            self.summary.configure(text=str(error), fg=RED)
            self.figure.clear()
            self.pdf_axis, self.cdf_axis = self.figure.subplots(2, 1)
            self.canvas.draw_idle()
            self.monte_carlo_figure.clear()
            self.monte_carlo_axis = self.monte_carlo_figure.subplots()
            self.monte_carlo_canvas.draw_idle()


def main() -> None:
    matplotlib.use("TkAgg")
    root = tk.Tk()
    RandomVariateLab(root)
    root.mainloop()


if __name__ == "__main__":
    main()
