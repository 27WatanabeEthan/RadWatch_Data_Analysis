"""
Efficiency calibration models for gamma-ray spectrometry.

Provides three detector efficiency models:

  PolynomialEfficiency
      ln(eff) = sum_i  z[i] * (ln(E / E_norm))^(d-i)
      where d = polynomial degree, E_norm defaults to 1461 keV (K-40).
      Fits in log-log space with weighted least squares and analytical
      uncertainty propagation from the covariance matrix.

  PowerLawEfficiency
      eff = a * E^b
      Suitable for detectors with simple monotonic response curves
      (e.g., Lab 11: eta = 4.8964 * E^(-0.931)).

  LogLogPolynomialEfficiency
      ln(eff) = C0 + C1*ln(S/E) + C2*(ln(S/E))^2 + ... + Cd*(ln(S/E))^d
      where S is a scaling factor (Lab 7 uses S=962).

All models duck-type with the legacy analysis_methods.Efficiency class
(get_eff, get_eff_error), so existing pipeline code that passes the
model through make_eff_cache() or eff_and_err() works unchanged.

Changes from legacy Efficiency class:
  - Fixed double-fit bug (weighted fit was overwritten by unweighted)
  - Deterministic analytical uncertainty (replaces MC sampling)
  - Adaptive polynomial degree selection via BIC
  - Multiple model types (polynomial, power-law, log-log)
  - Serialization with format versioning
"""

from __future__ import annotations

import json
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "EfficiencyModel",
    "PolynomialEfficiency",
    "PowerLawEfficiency",
    "LogLogPolynomialEfficiency",
    "select_polynomial_degree",
    "save_efficiency",
    "load_efficiency",
    "from_fish2019_json",
    "from_lab7_coefficients",
    "from_lab11_power_law",
]


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class EfficiencyModel(ABC):
    """
    Abstract base for all efficiency models.

    Every concrete subclass must implement:
      - get_eff(energy_keV) -> float
      - get_eff_error(energy_keV) -> float
      - __call__(energy_keV) -> (eff, eff_error)
      - model_type (property) -> str
      - to_dict() -> dict  (for serialization)
      - is_extrapolating(energy_keV) -> bool

    Efficiency values are always clamped to [1e-12, 1.0].
    """

    @abstractmethod
    def get_eff(self, energy_keV: float) -> float:
        """Return detector efficiency at *energy_keV*."""

    @abstractmethod
    def get_eff_error(self, energy_keV: float) -> float:
        """Return 1-sigma uncertainty on efficiency at *energy_keV*."""

    def __call__(self, energy_keV: float) -> Tuple[float, float]:
        """Return ``(eff, eff_error)`` tuple, clamped."""
        return self.get_eff(energy_keV), self.get_eff_error(energy_keV)

    @property
    @abstractmethod
    def model_type(self) -> str:
        """Short identifier string for the model family."""

    @abstractmethod
    def to_dict(self) -> dict:
        """Serialize model to a JSON-friendly dict."""

    @abstractmethod
    def is_extrapolating(self, energy_keV: float) -> bool:
        """True if *energy_keV* is outside the calibration anchor range
        (with 10 % margin on each side)."""

    @abstractmethod
    def print_report(self) -> None:
        """Print a diagnostic summary."""

    # Utility ------------------------------------------------------------------

    @staticmethod
    def _clamp(eff: float) -> float:
        """Clamp efficiency to [1e-12, 1.0]."""
        if not np.isfinite(eff) or eff <= 0:
            return 1e-12
        return float(np.clip(eff, 1e-12, 1.0))

    @staticmethod
    def _clamp_err(err: float) -> float:
        """Clamp error to >= 0, replacing NaN/inf with 0."""
        if not np.isfinite(err) or err < 0:
            return 0.0
        return float(err)


# ---------------------------------------------------------------------------
# Polynomial in log-log space
# ---------------------------------------------------------------------------

class PolynomialEfficiency(EfficiencyModel):
    """
    Polynomial model in log-log space::

        ln(eff) = z[0]*x^d + z[1]*x^(d-1) + ... + z[d]
        where x = ln(E / E_norm)

    This is identical to np.polyval(z, x).

    Parameters
    ----------
    z : array-like, shape (d+1,)
        Polynomial coefficients, highest-degree first (np.polyfit order).
    z_cov : array-like, shape (d+1, d+1) or None
        Covariance matrix of *z*.  When *None*, uncertainties are zero.
    e_norm : float
        Normalisation energy in keV.  Default 1461 (K-40 peak).
    anchors : dict or None
        Optional dict with keys ``"energies"``, ``"efficiencies"``,
        ``"uncertainties"`` — the calibration anchor data.
    """

    def __init__(
        self,
        z: Sequence[float],
        z_cov: Optional[Sequence[Sequence[float]]] = None,
        e_norm: float = 1461.0,
        anchors: Optional[Dict[str, list]] = None,
    ):
        self.z = np.asarray(z, dtype=np.float64)
        self.degree = len(self.z) - 1
        self.z_cov = (
            np.asarray(z_cov, dtype=np.float64) if z_cov is not None else None
        )
        self.e_norm = float(e_norm)
        self.anchors = anchors  # raw calibration points

    # -- core interface -------------------------------------------------------

    def get_eff(self, energy_keV: float) -> float:
        x = np.log(energy_keV / self.e_norm)
        ln_eff = np.polyval(self.z, x)
        return self._clamp(np.exp(ln_eff))

    def get_eff_error(self, energy_keV: float) -> float:
        """
        Analytical error propagation.

        For ln(eff) = z[0]*x^d + ... + z[d], the Jacobian w.r.t. z is::

            J = [x^d, x^(d-1), ..., x^0]

        var(ln_eff) = J @ cov @ J^T
        sigma(eff) = eff * sqrt(var(ln_eff))   (first-order delta method)
        """
        if self.z_cov is None:
            return 0.0
        x = np.log(energy_keV / self.e_norm)
        J = np.array([x ** (self.degree - i) for i in range(self.degree + 1)])
        var_ln = float(J @ self.z_cov @ J)
        if var_ln < 0:
            var_ln = 0.0
        eff = self.get_eff(energy_keV)
        return self._clamp_err(eff * np.sqrt(var_ln))

    # -- properties & helpers -------------------------------------------------

    @property
    def model_type(self) -> str:
        return "polynomial"

    def is_extrapolating(self, energy_keV: float) -> bool:
        if self.anchors is None or "energies" not in self.anchors:
            return False
        e_arr = np.asarray(self.anchors["energies"])
        lo = e_arr.min() * 0.9
        hi = e_arr.max() * 1.1
        return energy_keV < lo or energy_keV > hi

    def to_dict(self) -> dict:
        d: Dict[str, Any] = {
            "format_version": "2.0",
            "model_type": self.model_type,
            "degree": self.degree,
            "e_norm": self.e_norm,
            "parameters": self.z.tolist(),
        }
        if self.z_cov is not None:
            d["covariance"] = self.z_cov.tolist()
        if self.anchors is not None:
            d["anchors"] = self.anchors
        return d

    def _chi2_dof(self) -> Optional[float]:
        """Reduced chi-squared against anchors, if available."""
        if self.anchors is None:
            return None
        e = np.asarray(self.anchors.get("energies", []))
        eff = np.asarray(self.anchors.get("efficiencies", []))
        unc = np.asarray(self.anchors.get("uncertainties", []))
        if len(e) == 0 or len(eff) == 0 or len(unc) == 0:
            return None
        unc = np.where(unc > 0, unc, 1e-30)
        pred = np.array([self.get_eff(ei) for ei in e])
        chi2 = np.sum(((eff - pred) / unc) ** 2)
        dof = len(e) - (self.degree + 1)
        if dof <= 0:
            return None
        return float(chi2 / dof)

    def print_report(self) -> None:
        _print_box(self._build_report_lines())

    def _build_report_lines(self) -> List[str]:
        lines = [
            f"Model type      : {self.model_type}",
            f"Degree          : {self.degree}",
            f"E_norm          : {self.e_norm:.1f} keV",
            f"Coefficients    : {_fmt_vec(self.z)}",
        ]
        if self.z_cov is not None:
            cond = np.linalg.cond(self.z_cov)
            lines.append(f"Cov cond number : {cond:.2e}")
        chi2 = self._chi2_dof()
        if chi2 is not None:
            lines.append(f"Chi2 / dof      : {chi2:.4f}")
        if self.anchors is not None and "energies" in self.anchors:
            lines.append(f"Anchor count    : {len(self.anchors['energies'])}")
            e_arr = np.asarray(self.anchors["energies"])
            lines.append(
                f"Anchor range    : {e_arr.min():.1f} - {e_arr.max():.1f} keV"
            )
            # Residuals
            eff_arr = np.asarray(self.anchors["efficiencies"])
            pred = np.array([self.get_eff(ei) for ei in e_arr])
            resid_pct = 100.0 * (pred - eff_arr) / np.where(eff_arr != 0, eff_arr, 1e-30)
            lines.append("Anchor residuals (%):")
            for ei, ri in zip(e_arr, resid_pct):
                flag = " *" if abs(ri) > 10 else ""
                lines.append(f"  {ei:>8.2f} keV : {ri:+.2f}%{flag}")
        # Warnings
        if self.z_cov is not None:
            cond = np.linalg.cond(self.z_cov)
            if cond > 1e8:
                lines.append("WARNING: covariance matrix is ill-conditioned")
        if chi2 is not None and chi2 > 3.0:
            lines.append("WARNING: chi2/dof > 3 — poor fit quality")
        return lines

    # -- fitting from anchor data ---------------------------------------------

    @classmethod
    def fit(
        cls,
        energies: Sequence[float],
        efficiencies: Sequence[float],
        uncertainties: Sequence[float],
        degree: Optional[int] = None,
        e_norm: float = 1461.0,
        min_degree: int = 2,
        max_degree: int = 6,
    ) -> "PolynomialEfficiency":
        """
        Weighted least-squares fit in log-log space.

        If *degree* is None, adaptive selection via BIC is used.
        """
        e_arr = np.asarray(energies, dtype=np.float64)
        eff_arr = np.asarray(efficiencies, dtype=np.float64)
        unc_arr = np.asarray(uncertainties, dtype=np.float64)

        if degree is None:
            degree = select_polynomial_degree(
                e_arr, eff_arr, unc_arr,
                min_degree=min_degree, max_degree=max_degree,
                e_norm=e_norm,
            )

        x = np.log(e_arr / e_norm)
        y = np.log(eff_arr)
        # Weights: propagate unc in eff to unc in ln(eff) via delta method.
        # sigma(ln(eff)) ~ unc / eff
        w = eff_arr / unc_arr  # = 1 / sigma(ln(eff))

        z, z_cov = np.polyfit(x, y, degree, w=w, cov=True)

        anchors = {
            "energies": e_arr.tolist(),
            "efficiencies": eff_arr.tolist(),
            "uncertainties": unc_arr.tolist(),
        }
        return cls(z=z, z_cov=z_cov, e_norm=e_norm, anchors=anchors)


# ---------------------------------------------------------------------------
# Power-law model
# ---------------------------------------------------------------------------

class PowerLawEfficiency(EfficiencyModel):
    """
    Power-law efficiency model::

        eff = a * E^b

    Parameters
    ----------
    a, b : float
        Power-law coefficients.
    a_err, b_err : float, optional
        Uncertainties on *a* and *b*.  When not supplied, get_eff_error
        returns 0.
    e_range : tuple of float, optional
        (E_min, E_max) in keV for extrapolation checks.
    """

    def __init__(
        self,
        a: float,
        b: float,
        a_err: float = 0.0,
        b_err: float = 0.0,
        ab_cov: float = 0.0,
        e_range: Optional[Tuple[float, float]] = None,
    ):
        self.a = float(a)
        self.b = float(b)
        self.a_err = float(a_err)
        self.b_err = float(b_err)
        self.ab_cov = float(ab_cov)
        self.e_range = e_range

    def get_eff(self, energy_keV: float) -> float:
        eff = self.a * energy_keV ** self.b
        return self._clamp(eff)

    def get_eff_error(self, energy_keV: float) -> float:
        if self.a_err == 0.0 and self.b_err == 0.0:
            return 0.0
        # Propagation: eff = a * E^b
        # d(eff)/da = E^b             -> (E^b * a_err)^2
        # d(eff)/db = a * E^b * ln(E) -> (a * E^b * ln(E) * b_err)^2
        # cross term: 2 * E^b * (a * E^b * ln(E)) * ab_cov
        E = energy_keV
        lnE = np.log(E)
        Eb = E ** self.b
        var = (
            (Eb * self.a_err) ** 2
            + (self.a * Eb * lnE * self.b_err) ** 2
            + 2 * Eb * (self.a * Eb * lnE) * self.ab_cov
        )
        return self._clamp_err(np.sqrt(max(var, 0.0)))

    @property
    def model_type(self) -> str:
        return "power_law"

    def is_extrapolating(self, energy_keV: float) -> bool:
        if self.e_range is None:
            return False
        lo = self.e_range[0] * 0.9
        hi = self.e_range[1] * 1.1
        return energy_keV < lo or energy_keV > hi

    def to_dict(self) -> dict:
        d: Dict[str, Any] = {
            "format_version": "2.0",
            "model_type": self.model_type,
            "a": self.a,
            "b": self.b,
            "a_err": self.a_err,
            "b_err": self.b_err,
            "ab_cov": self.ab_cov,
        }
        if self.e_range is not None:
            d["e_range"] = list(self.e_range)
        return d

    def print_report(self) -> None:
        lines = [
            f"Model type : {self.model_type}",
            f"a          : {self.a:.6g}  +/- {self.a_err:.4g}",
            f"b          : {self.b:.6g}  +/- {self.b_err:.4g}",
        ]
        if self.e_range is not None:
            lines.append(
                f"E range    : {self.e_range[0]:.1f} - {self.e_range[1]:.1f} keV"
            )
        _print_box(lines)


# ---------------------------------------------------------------------------
# Log-log polynomial (Lab 7 style)
# ---------------------------------------------------------------------------

class LogLogPolynomialEfficiency(EfficiencyModel):
    """
    Log-log polynomial with inverted argument::

        ln(eff) = C0 + C1*u + C2*u^2 + ... + Cd*u^d
        where u = ln(S / E)

    This is the convention used by Lab 7.

    Parameters
    ----------
    coeffs : sequence of float
        [C0, C1, C2, ..., Cd], lowest-degree first.
    S : float
        Scaling energy (Lab 7 uses 962 keV).
    cov : array-like, optional
        Covariance matrix of coefficients.
    anchors : dict, optional
        Calibration anchor data.
    """

    def __init__(
        self,
        coeffs: Sequence[float],
        S: float = 962.0,
        cov: Optional[Sequence[Sequence[float]]] = None,
        anchors: Optional[Dict[str, list]] = None,
    ):
        self.coeffs = np.asarray(coeffs, dtype=np.float64)
        self.degree = len(self.coeffs) - 1
        self.S = float(S)
        self.cov = np.asarray(cov, dtype=np.float64) if cov is not None else None
        self.anchors = anchors

    def _eval_ln_eff(self, energy_keV: float) -> float:
        u = np.log(self.S / energy_keV)
        return sum(self.coeffs[i] * u ** i for i in range(len(self.coeffs)))

    def get_eff(self, energy_keV: float) -> float:
        return self._clamp(np.exp(self._eval_ln_eff(energy_keV)))

    def get_eff_error(self, energy_keV: float) -> float:
        if self.cov is None:
            return 0.0
        u = np.log(self.S / energy_keV)
        J = np.array([u ** i for i in range(len(self.coeffs))])
        var_ln = float(J @ self.cov @ J)
        if var_ln < 0:
            var_ln = 0.0
        eff = self.get_eff(energy_keV)
        return self._clamp_err(eff * np.sqrt(var_ln))

    @property
    def model_type(self) -> str:
        return "loglog_polynomial"

    def is_extrapolating(self, energy_keV: float) -> bool:
        if self.anchors is None or "energies" not in self.anchors:
            return False
        e_arr = np.asarray(self.anchors["energies"])
        lo = e_arr.min() * 0.9
        hi = e_arr.max() * 1.1
        return energy_keV < lo or energy_keV > hi

    def to_dict(self) -> dict:
        d: Dict[str, Any] = {
            "format_version": "2.0",
            "model_type": self.model_type,
            "degree": self.degree,
            "S": self.S,
            "coefficients": self.coeffs.tolist(),
        }
        if self.cov is not None:
            d["covariance"] = self.cov.tolist()
        if self.anchors is not None:
            d["anchors"] = self.anchors
        return d

    def print_report(self) -> None:
        lines = [
            f"Model type  : {self.model_type}",
            f"Degree      : {self.degree}",
            f"S (scaling) : {self.S:.1f} keV",
            f"Coefficients: {_fmt_vec(self.coeffs)}",
        ]
        if self.cov is not None:
            lines.append(f"Cov cond    : {np.linalg.cond(self.cov):.2e}")
        if self.anchors is not None and "energies" in self.anchors:
            e_arr = np.asarray(self.anchors["energies"])
            lines.append(f"Anchor range: {e_arr.min():.1f} - {e_arr.max():.1f} keV")
        _print_box(lines)


# ---------------------------------------------------------------------------
# BIC degree selection
# ---------------------------------------------------------------------------

def select_polynomial_degree(
    energies: Sequence[float],
    efficiencies: Sequence[float],
    uncertainties: Sequence[float],
    min_degree: int = 2,
    max_degree: int = 6,
    e_norm: float = 1461.0,
) -> int:
    """
    Select optimal polynomial degree via the Bayesian Information Criterion.

    The fit is performed in log-log space::

        ln(eff) = sum_i z[i] * (ln(E / E_norm))^(d-i)

    BIC = n * ln(RSS / n) + k * ln(n), where k = degree + 1.

    The function never selects degree >= n_anchors - 1 to avoid
    overfitting.

    Parameters
    ----------
    energies, efficiencies, uncertainties : array-like
        Calibration anchor data.
    min_degree, max_degree : int
        Candidate degree range (inclusive).
    e_norm : float
        Normalisation energy in keV.

    Returns
    -------
    int
        Degree with lowest BIC.
    """
    e_arr = np.asarray(energies, dtype=np.float64)
    eff_arr = np.asarray(efficiencies, dtype=np.float64)
    unc_arr = np.asarray(uncertainties, dtype=np.float64)
    n = len(e_arr)

    x = np.log(e_arr / e_norm)
    y = np.log(eff_arr)
    w = eff_arr / unc_arr

    best_bic = np.inf
    best_deg = min_degree

    for deg in range(min_degree, max_degree + 1):
        if deg >= n - 1:
            break
        k = deg + 1
        z = np.polyfit(x, y, deg, w=w)
        y_pred = np.polyval(z, x)
        rss = np.sum((y - y_pred) ** 2)
        if rss <= 0:
            rss = 1e-30
        bic = n * np.log(rss / n) + k * np.log(n)
        if bic < best_bic:
            best_bic = bic
            best_deg = deg

    return best_deg


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def save_efficiency(model: EfficiencyModel, path: str) -> None:
    """Save an efficiency model to JSON."""
    d = model.to_dict()
    with open(path, "w") as f:
        json.dump(d, f, indent=2)


def load_efficiency(path: str) -> EfficiencyModel:
    """
    Load an efficiency model from JSON.

    Auto-detects legacy format (analysis_methods.Efficiency.save_fit)
    vs. new ``format_version: "2.0"`` format.
    """
    with open(path, "r") as f:
        d = json.load(f)

    # New format ---------------------------------------------------------------
    if d.get("format_version") == "2.0":
        mt = d["model_type"]
        if mt == "polynomial":
            return PolynomialEfficiency(
                z=d["parameters"],
                z_cov=d.get("covariance"),
                e_norm=d.get("e_norm", 1461.0),
                anchors=d.get("anchors"),
            )
        if mt == "power_law":
            return PowerLawEfficiency(
                a=d["a"], b=d["b"],
                a_err=d.get("a_err", 0.0),
                b_err=d.get("b_err", 0.0),
                ab_cov=d.get("ab_cov", 0.0),
                e_range=tuple(d["e_range"]) if "e_range" in d else None,
            )
        if mt == "loglog_polynomial":
            return LogLogPolynomialEfficiency(
                coeffs=d["coefficients"],
                S=d.get("S", 962.0),
                cov=d.get("covariance"),
                anchors=d.get("anchors"),
            )
        raise ValueError(f"Unknown model_type '{mt}' in efficiency JSON")

    # Legacy format ------------------------------------------------------------
    if "parameters" in d and "covariance" in d:
        anchors = {}
        if "energies" in d:
            anchors["energies"] = d["energies"]
        if "efficiencies" in d:
            anchors["efficiencies"] = d["efficiencies"]
        if "uncertainties" in d:
            anchors["uncertainties"] = d["uncertainties"]
        return PolynomialEfficiency(
            z=d["parameters"],
            z_cov=d["covariance"],
            e_norm=1461.0,
            anchors=anchors if anchors else None,
        )

    raise ValueError("Unrecognised efficiency JSON format")


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------

def from_fish2019_json(path: str) -> PolynomialEfficiency:
    """
    Load the fish-2019 calibration JSON (legacy format).

    The file contains degree-4 polynomial coefficients, a 5x5 covariance
    matrix, and six calibration anchors — all in the ln(E/1461) basis.
    """
    return load_efficiency(path)  # type: ignore[return-value]


def from_lab7_coefficients(
    C0: float,
    C1: float,
    C2: float,
    C3: float,
    C4: float,
    C5: float,
    S: float = 962.0,
    anchors: Optional[Dict[str, list]] = None,
) -> LogLogPolynomialEfficiency:
    """
    Build a Lab-7-style log-log polynomial from explicit coefficients.

    Lab 7 convention: ln(eff) = C0 + C1*u + C2*u^2 + ... + C5*u^5
    where u = ln(S/E).
    """
    return LogLogPolynomialEfficiency(
        coeffs=[C0, C1, C2, C3, C4, C5],
        S=S,
        anchors=anchors,
    )


def from_lab11_power_law(
    a: float = 4.8964,
    b: float = -0.931,
    a_err: float = 0.0,
    b_err: float = 0.0,
) -> PowerLawEfficiency:
    """
    Build Lab 11's power-law model: eta = a * E^b.

    Default values: a = 4.8964, b = -0.931.
    """
    return PowerLawEfficiency(a=a, b=b, a_err=a_err, b_err=b_err)


# ---------------------------------------------------------------------------
# Report formatting helpers
# ---------------------------------------------------------------------------

def _fmt_vec(v: np.ndarray, precision: int = 6) -> str:
    return "[" + ", ".join(f"{x:.{precision}g}" for x in v) + "]"


def _print_box(lines: List[str]) -> None:
    """Print lines inside a simple ASCII box."""
    width = max(len(l) for l in lines) + 2
    bar = "+" + "-" * width + "+"
    print(bar)
    for l in lines:
        print(f"| {l:<{width - 1}}|")
    print(bar)
