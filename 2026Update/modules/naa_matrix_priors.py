"""
NAA Matrix Priors — Sample-matrix plausibility scoring
and irradiation container artifact correction.

This module provides element-level priors encoding which elements are
expected/plausible/impossible in different sample types.  Used as S_matrix
in the confidence scoring pipeline.

Container profiles encode which elements to expect from the irradiation
vessel (e.g., Al from aluminum foil, Cl from polyethylene vials).
These are merged with the sample matrix prior via max() so container
elements never suppress sample priors.

Matrix priors can be loaded from a pre-generated JSON LUT, or computed
dynamically at pipeline startup using live nuclear data (V20).

Available matrix profiles (generated from CRMs + expert curation):

    fish_tissue, shellfish, plant_tissue, soil_sediment,
    water_filtered, air_filter, reactor_material, none

Available container profiles:

    aluminum_foil, polyethylene_vial, quartz_ampoule, custom, none

Values are [0, 1] representing prior probability of NAA detection:
    1.0  = always detectable in this matrix
    0.50 = sometimes detectable
    0.10 = rarely detectable, suspicious
    0.00 = physically impossible (noble gases in solid matrix)

Default for unlisted elements: 0.50 (neutral for unknown elements).

Usage::

    from naa_matrix_priors import get_merged_prior
    # Preferred — combines sample + container automatically:
    merged = get_merged_prior(config)

    # V20 dynamic mode — compute from live nuclear data:
    from naa_matrix_priors import build_dynamic_priors
    priors = build_dynamic_priors(config, xs_lut, abund_dict, gamma_db, chain_lut)
"""

import json
import math
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# =====================================================================
#  Constants
# =====================================================================

DEFAULT_PRIOR: float = 0.50  # neutral score for unlisted elements (V20: was 0.30)

NOBLE_GASES = {"He", "Ne", "Ar", "Kr", "Xe", "Rn"}

_KNOWN_PROFILES = [
    "fish_tissue",
    "shellfish",
    "plant_tissue",
    "soil_sediment",
    "water_filtered",
    "air_filter",
    "reactor_material",
    "none",
]


# =====================================================================
#  JSON LUT Loading
# =====================================================================

_LOADED_PRIORS: Optional[Dict[str, Dict[str, float]]] = None

_LUT_SEARCH_PATHS = [
    Path("data/matrix_priors_lut.json"),
    Path("../data/matrix_priors_lut.json"),
    Path(__file__).parent / "data" / "matrix_priors_lut.json",
    Path(__file__).parent.parent / "data" / "matrix_priors_lut.json",
]

# Embedded priors fallback — static snapshot exported from generate_matrix_luts.py
_EMBEDDED_SEARCH_PATHS = [
    Path("data/matrix_priors_embedded.json"),
    Path("../data/matrix_priors_embedded.json"),
    Path(__file__).parent / "data" / "matrix_priors_embedded.json",
    Path(__file__).parent.parent / "data" / "matrix_priors_embedded.json",
]

_EMBEDDED_PRIORS_CACHE: Optional[Dict[str, Dict[str, float]]] = None


def _load_json_priors() -> Dict[str, Dict[str, float]]:
    """
    Load matrix priors from JSON LUT.

    Raises FileNotFoundError with a helpful message if the JSON
    is not found in any of the search paths.
    """
    global _LOADED_PRIORS
    if _LOADED_PRIORS is not None:
        return _LOADED_PRIORS

    for path in _LUT_SEARCH_PATHS:
        if path.exists():
            try:
                with open(path) as f:
                    _LOADED_PRIORS = json.load(f)
                logger.info(
                    f"Loaded matrix priors from {path} "
                    f"({len(_LOADED_PRIORS)} profiles)"
                )
                return _LOADED_PRIORS
            except Exception as e:
                logger.warning(f"Failed to load {path}: {e}")

    # Not found anywhere — give a clear error
    searched = "\n  ".join(str(p.resolve()) for p in _LUT_SEARCH_PATHS)
    raise FileNotFoundError(
        "Matrix priors JSON not found.  Searched:\n"
        f"  {searched}\n\n"
        "Generate it by running:\n"
        "  python generate_matrix_luts.py --output-dir data/\n\n"
        "Or from the notebook, Cell 3 (Config + LUT loading) does this "
        "automatically on first run."
    )


def reload_priors() -> None:
    """Force reload of JSON priors (e.g. after regenerating LUTs)."""
    global _LOADED_PRIORS
    _LOADED_PRIORS = None
    _load_json_priors()


def _load_priors_from_json(
    data_dir: Optional[str] = None,
) -> Optional[Dict[str, Dict[str, float]]]:
    """
    Load matrix priors from the embedded JSON fallback file.

    This provides a static snapshot of priors (exported from
    generate_matrix_luts.py) that works even when the full LUT
    generation pipeline is not available.  Results are cached
    after the first successful load.

    Parameters
    ----------
    data_dir : str, optional
        Directory containing ``matrix_priors_embedded.json``.
        If None, searches the standard paths.

    Returns
    -------
    dict or None
        {matrix_type: {element: float}} if found, else None.
    """
    global _EMBEDDED_PRIORS_CACHE
    if _EMBEDDED_PRIORS_CACHE is not None:
        return _EMBEDDED_PRIORS_CACHE

    search = list(_EMBEDDED_SEARCH_PATHS)
    if data_dir is not None:
        search.insert(0, Path(data_dir) / "matrix_priors_embedded.json")

    for path in search:
        if path.exists():
            try:
                with open(path) as f:
                    _EMBEDDED_PRIORS_CACHE = json.load(f)
                logger.info(
                    f"Loaded embedded matrix priors from {path} "
                    f"({len(_EMBEDDED_PRIORS_CACHE)} profiles)"
                )
                return _EMBEDDED_PRIORS_CACHE
            except Exception as e:
                logger.warning(f"Failed to load embedded priors {path}: {e}")

    logger.debug("No embedded matrix priors JSON found.")
    return None


# =====================================================================
#  MATRIX_PROFILES — lazy-loaded registry for backward compatibility
# =====================================================================
#
#  Old code does:  from naa_matrix_priors import MATRIX_PROFILES
#  We support this via a lazy-loading dict wrapper.

class _LazyProfiles(dict):
    """Dict that loads from JSON on first access."""

    _loaded = False

    def _ensure_loaded(self):
        if not self._loaded:
            try:
                data = _load_json_priors()
                super().update(data)
            except FileNotFoundError:
                # Fall back to embedded priors snapshot
                embedded = _load_priors_from_json()
                if embedded is not None:
                    super().update(embedded)
                    logger.info(
                        "MATRIX_PROFILES loaded from embedded priors fallback."
                    )
                else:
                    logger.warning(
                        "MATRIX_PROFILES: no JSON LUT or embedded priors found. "
                        "Run generate_matrix_luts.py first."
                    )
            self._loaded = True

    def __getitem__(self, key):
        self._ensure_loaded()
        return super().__getitem__(key)

    def __contains__(self, key):
        self._ensure_loaded()
        return super().__contains__(key)

    def __iter__(self):
        self._ensure_loaded()
        return super().__iter__()

    def keys(self):
        self._ensure_loaded()
        return super().keys()

    def values(self):
        self._ensure_loaded()
        return super().values()

    def items(self):
        self._ensure_loaded()
        return super().items()

    def __len__(self):
        self._ensure_loaded()
        return super().__len__()

    def __repr__(self):
        self._ensure_loaded()
        return f"MATRIX_PROFILES({list(self.keys())})"


MATRIX_PROFILES = _LazyProfiles()


# =====================================================================
#  Public API
# =====================================================================

def get_matrix_prior(
    matrix_type: str,
    custom_prior: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """
    Get the matrix prior table for a given sample type.

    Parameters
    ----------
    matrix_type : str
        One of: "fish_tissue", "shellfish", "plant_tissue",
        "soil_sediment", "water_filtered", "air_filter",
        "reactor_material", "none", or "custom".
    custom_prior : dict, optional
        User-provided prior table (required if matrix_type == "custom").

    Returns
    -------
    dict[str, float]
        Element → prior score mapping.
    """
    if matrix_type == "custom":
        if custom_prior is None:
            logger.warning(
                "matrix_type='custom' but no custom_prior provided. "
                "Using empty prior (all elements get default)."
            )
            return {}
        return custom_prior

    if matrix_type == "none":
        return {}

    # Try the generated LUT first (matrix_priors_lut.json)
    try:
        priors = _load_json_priors()
        if matrix_type in priors:
            profile = priors[matrix_type]
            if profile:  # non-empty
                return profile
    except FileNotFoundError:
        logger.debug(
            "Generated LUT not found, falling back to embedded priors."
        )

    # Fallback: embedded priors snapshot (matrix_priors_embedded.json)
    embedded = _load_priors_from_json()
    if embedded is not None and matrix_type in embedded:
        profile = embedded[matrix_type]
        if profile:
            return profile

    # Unknown profile — warn with available options
    try:
        priors = _load_json_priors()
        available = sorted(priors.keys())
    except FileNotFoundError:
        available = (
            sorted(embedded.keys()) if embedded else _KNOWN_PROFILES
        )
    logger.warning(
        f"Unknown matrix_type '{matrix_type}'. "
        f"Available: {available}. Using 'none' (all defaults)."
    )
    return {}


def score_element(
    element: str,
    matrix_prior: Dict[str, float],
    overrides: Optional[Dict[str, float]] = None,
    default: float = DEFAULT_PRIOR,
) -> float:
    """
    Get S_matrix score for a single element.

    Parameters
    ----------
    element : str
        Element symbol (e.g., "Na", "Hg", "Xe").
    matrix_prior : dict
        From get_matrix_prior().
    overrides : dict, optional
        User overrides (e.g., {"Pt": 0.80} if Pt expected).
    default : float
        Score for elements not in the prior table (default: 0.30).

    Returns
    -------
    float
        S_matrix score in [0, 1].
    """
    if overrides and element in overrides:
        return float(overrides[element])
    return float(matrix_prior.get(element, default))


def is_hard_reject(
    element: str,
    matrix_prior: Dict[str, float],
    overrides: Optional[Dict[str, float]] = None,
) -> bool:
    """Check if an element should be hard-rejected (S_matrix = 0)."""
    return score_element(element, matrix_prior, overrides) == 0.0


# =====================================================================
#  Physics-based impossible element check (V20)
# =====================================================================
#
#  Noble gases cannot produce gamma lines in NAA because they don't
#  form stable compounds in any solid/liquid matrix.  This is a physics
#  fact independent of the sample matrix classification.
#
#  Previously this was enforced via score_element() == 0.0 which relied
#  on the matrix LUT having noble gases scored at 0.  V20 decouples
#  this from the LUT so noble gases are always rejected regardless of
#  matrix type (including matrix="none").

NAA_IMPOSSIBLE_ELEMENTS = frozenset(NOBLE_GASES)


def is_physics_impossible(element: str) -> bool:
    """
    Check if an element is physically impossible to detect via NAA.

    Currently: noble gases (He, Ne, Ar, Kr, Xe, Rn) cannot produce
    gamma lines in any solid/liquid matrix.

    This is independent of the sample matrix — it's a physics constraint,
    not a matrix plausibility prior.

    Parameters
    ----------
    element : str
        Element symbol (e.g., "Na", "Xe").

    Returns
    -------
    bool
        True if the element is physically impossible in NAA.
    """
    return element in NAA_IMPOSSIBLE_ELEMENTS


def get_available_profiles() -> List[str]:
    """List all available matrix profile names."""
    try:
        priors = _load_json_priors()
        return sorted(priors.keys())
    except FileNotFoundError:
        embedded = _load_priors_from_json()
        if embedded is not None:
            return sorted(embedded.keys())
        return _KNOWN_PROFILES


# =====================================================================
#  Container Profiles
# =====================================================================
#
#  Irradiation container materials contribute their own activation peaks.
#  These profiles are merged into the sample matrix prior so the pipeline
#  expects container-sourced elements rather than flagging them as
#  anomalous.

# Import container data from the LUT generator (single source of truth).
# Fall back to a minimal built-in set if the generator isn't available.
try:
    from generate_matrix_luts import CONTAINER_PROFILES as _CONTAINER_PROFILES
except ImportError:
    _CONTAINER_PROFILES = {
        "aluminum_foil": {"Al": 0.95, "Fe": 0.15, "Si": 0.10, "Cu": 0.08, "Mn": 0.08},
        "polyethylene_vial": {"Cl": 0.35, "Na": 0.05},
        "quartz_ampoule": {"Si": 0.20, "Na": 0.10},
        "none": {},
    }


def get_container_prior(
    container_type: str,
    custom_prior: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """
    Get the container artifact prior for a given container type.

    Parameters
    ----------
    container_type : str
        One of: "aluminum_foil", "polyethylene_vial", "quartz_ampoule",
        "custom", or "none".
    custom_prior : dict, optional
        User-provided container prior (required if container_type == "custom").

    Returns
    -------
    dict[str, float]
        Element → prior score mapping for the container.
    """
    if container_type == "custom":
        if custom_prior is None:
            logger.warning(
                "container_type='custom' but no custom_prior provided. "
                "Using empty container prior."
            )
            return {}
        return custom_prior

    if container_type == "none" or not container_type:
        return {}

    if container_type in _CONTAINER_PROFILES:
        return _CONTAINER_PROFILES[container_type]

    available = sorted(_CONTAINER_PROFILES.keys())
    logger.warning(
        f"Unknown container_type '{container_type}'. "
        f"Available: {available}. Using 'none' (no container correction)."
    )
    return {}


def get_merged_prior(
    config,
    custom_matrix_prior: Optional[Dict[str, float]] = None,
    custom_container_prior: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """
    Build the combined matrix + container prior from config.

    Merges sample matrix priors and container artifact priors using
    max() — a container element never lowers a sample prior, it only
    boosts elements that would otherwise be unexpected.

    Parameters
    ----------
    config : NAAConfig
        Must have .sample_matrix and .container_type attributes.
    custom_matrix_prior : dict, optional
        Override for config.custom_matrix_prior.
    custom_container_prior : dict, optional
        Override for config.custom_container_prior.

    Returns
    -------
    dict[str, float]
        Merged element → prior score mapping.
    """
    # Sample matrix prior
    sample_prior = get_matrix_prior(
        getattr(config, "sample_matrix", "none"),
        custom_prior=custom_matrix_prior or getattr(config, "custom_matrix_prior", None),
    )

    # Container prior
    container_prior = get_container_prior(
        getattr(config, "container_type", "none"),
        custom_prior=custom_container_prior or getattr(config, "custom_container_prior", None),
    )

    if not container_prior:
        return sample_prior

    # Merge: max() per element — container only boosts, never suppresses
    merged = dict(sample_prior)
    for elt, score in container_prior.items():
        merged[elt] = max(merged.get(elt, DEFAULT_PRIOR), score)

    return merged


def get_available_container_types() -> List[str]:
    """List all available container type names."""
    return sorted(_CONTAINER_PROFILES.keys())


# =====================================================================
#  V20: Dynamic FOM Computation from Pipeline Nuclear Data
# =====================================================================
#
#  Computes figure-of-merit (FOM) and detection limit proxy ON THE FLY
#  using the nuclear data already loaded by the pipeline (xs_lut,
#  gamma_db, chain_lut, abund_dict).  No separate generation step
#  needed.  Always fresh, zero maintenance.
#
#  Key equations:
#    FOM = σ_th × θ × BR_max
#    DL  = min_counts × A / (N_A × σ_th × θ × BR × ε × Φ × t_irr × m)
#    S_matrix = sigmoid(log10(C_typical / DL), k=1.8)

NOBLE_GASES_SET = frozenset({"He", "Ne", "Ar", "Kr", "Xe", "Rn"})
PURE_BETA_ELEMENTS = frozenset({"P", "S", "Si", "B"})


@dataclass
class PathwayFOM:
    """Figure-of-merit for a single activation pathway."""
    target: str          # e.g. "Na23"  (stable parent)
    product: str         # e.g. "Na24"  (activated daughter)
    reaction: str        # "(n,g)" or "(n,p)"
    sigma_th: float      # thermal XS in barns
    sigma_fast: float    # fast XS in barns
    abundance: float     # natural isotopic abundance (fraction 0-1)
    br_max: float        # strongest gamma BR (fraction 0-1)
    half_life_s: float   # product half-life (seconds)
    gamma_keV: float     # energy of strongest gamma (keV)
    efficiency: float    # detector efficiency at gamma_keV
    s_timing: float      # timing factor (saturation × decay × counting)
    fom: float           # pathway FOM = rate_proxy × br × ε × s_timing


@dataclass
class DynamicFOM:
    """
    Aggregate figure-of-merit for one element across ALL activation pathways.

    FOM_element = Σ_pathways [ RateProxy_i × BR_i × ε(E_γ,i) × S_timing_i ]

    Where:
      RateProxy = (φ_th·σ_th + φ_fast·σ_fast)/(φ_th+φ_fast) × θ
      S_timing  = (1 - e^(-λ·t_irr)) × e^(-λ·t_decay) × (1 - e^(-λ·t_count))
      ε(E_γ)   = detector efficiency at gamma energy
      BR        = branching ratio of strongest gamma line for each product
    """
    element: str                               # e.g. "Br"
    fom: float                                 # total FOM (sum of all pathways)
    pathways: List[PathwayFOM] = field(default_factory=list)

    # Convenience: best single pathway (for display / backward compat)
    @property
    def target(self) -> str:
        return self.best.target if self.best else ""

    @property
    def product(self) -> str:
        return self.best.product if self.best else ""

    @property
    def sigma_th(self) -> float:
        return self.best.sigma_th if self.best else 0.0

    @property
    def abundance(self) -> float:
        return self.best.abundance if self.best else 0.0

    @property
    def br_max(self) -> float:
        return self.best.br_max if self.best else 0.0

    @property
    def half_life_s(self) -> float:
        return self.best.half_life_s if self.best else 0.0

    @property
    def gamma_keV(self) -> float:
        return self.best.gamma_keV if self.best else 0.0

    @property
    def best(self) -> Optional[PathwayFOM]:
        """Pathway with highest individual FOM."""
        if not self.pathways:
            return None
        return max(self.pathways, key=lambda p: p.fom)


def _sigmoid(x: float, k: float = 2.0, x0: float = 0.0) -> float:
    """Logistic sigmoid: 1 / (1 + exp(-k*(x - x0)))."""
    z = k * (x - x0)
    if z > 500:
        return 1.0
    if z < -500:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _compute_s_timing(
    half_life_s: float,
    irr_time_s: float = 7200.0,
    decay_time_s: float = 3600.0,
    count_time_s: float = 7200.0,
) -> float:
    """
    Timing sensitivity factor for NAA.

    S_timing = (1 - e^(-λ·t_irr)) × e^(-λ·t_decay) × (1 - e^(-λ·t_count))

    Captures saturation during irradiation, decay during cooling,
    and fraction decaying during counting window.
    """
    if half_life_s <= 0:
        return 0.0
    lam = math.log(2) / half_life_s
    sat = 1.0 - math.exp(-lam * irr_time_s)
    decay = math.exp(-lam * decay_time_s)
    count = 1.0 - math.exp(-lam * count_time_s)
    return sat * decay * count


def _get_efficiency(eff_func: Any, energy_keV: float) -> float:
    """Get detector efficiency at a given energy. Returns 0.015 default."""
    if eff_func is None:
        return 0.015  # reasonable HPGe default
    try:
        if hasattr(eff_func, "get_eff"):
            val = float(eff_func.get_eff(energy_keV))
        else:
            val = float(eff_func(energy_keV))
        if not np.isfinite(val) or val <= 0:
            return 0.015
        return min(val, 1.0)
    except Exception:
        return 0.015


def compute_element_fom(
    element: str,
    xs_lut: Any,
    abund_dict: Dict[str, float],
    gamma_db: Any,
    chain_lut: dict,
    eff_func: Any = None,
    phi_th: float = 1e12,
    phi_fast: float = 1e11,
    irr_time_s: float = 7200.0,
    decay_time_s: float = 3600.0,
    count_time_s: float = 7200.0,
    chain_cache: Optional[Dict[tuple, float]] = None,
) -> Optional[DynamicFOM]:
    """
    Compute aggregate activation FOM for an element across ALL pathways.

    For each stable isotope of the element, tries both (n,gamma) and (n,p)
    reactions. Each viable pathway contributes to the total FOM:

        FOM_element = Σ [ RateProxy_i × BR_i × ε(E_γ,i) × S_timing_i ]

    Where:
        RateProxy = (φ_th·σ_th + φ_fast·σ_fast) / (φ_th + φ_fast) × θ
        S_timing  = (1-e^(-λ·t_irr)) × e^(-λ·t_decay) × (1-e^(-λ·t_count))

    Parameters
    ----------
    element : str
        Element symbol (e.g. "Na", "Br").
    xs_lut : pd.DataFrame
        Cross-section lookup table.
    abund_dict : dict
        {isotope_name: abundance_fraction} mapping.
    gamma_db : pd.DataFrame
        Gamma-ray database.
    chain_lut : dict
        Decay chain LUT (from decay_chain_lut.json).
    eff_func : callable, optional
        Detector efficiency function ε(E_keV). If None, uses 0.015 default.
    phi_th : float
        Thermal neutron flux (n/cm²/s).
    phi_fast : float
        Fast neutron flux (n/cm²/s).
    irr_time_s : float
        Irradiation time (seconds).
    decay_time_s : float
        Decay/cooling time before counting (seconds).
    count_time_s : float
        Counting time (seconds).
    chain_cache : dict, optional
        Pre-computed XS lookups from expand_parent_hypotheses(), keyed by
        (parent_isotope, reaction, energy) -> float. When provided, cached
        values are used instead of calling get_cross_section() again.

    Returns
    -------
    DynamicFOM or None if no viable pathway found.
    """
    from naa_nuclear_data import get_cross_section, fetch_expected_lines
    from nuclear_data_unified import get_half_life

    # Build Z→symbol map for (n,p) product lookup
    z_to_sym = {}
    for _k, _e in chain_lut.items():
        _z = _e.get("z")
        _s = _e.get("symbol")
        if _z and _s:
            z_to_sym[_z] = _s

    # Find stable isotopes of this element
    stable_targets = []
    for key, entry in chain_lut.items():
        if (entry.get("symbol") == element
                and entry.get("stable")
                and entry.get("abundance") is not None
                and entry["abundance"] > 0):
            stable_targets.append((key, entry["a"], entry["z"], entry["abundance"]))

    if not stable_targets:
        return None

    HL_MIN = 1.0
    HL_MAX = 5e8
    phi_sum = max(phi_th + phi_fast, 1e-20)

    pathways: List[PathwayFOM] = []

    for target_key, mass_a, target_z, abundance in stable_targets:
        target_iso = f"{element}{mass_a}"
        theta = abundance

        # Define candidate reactions: (reaction_str, product_iso)
        # (n,gamma): same element, A+1
        # (n,p): Z-1 element, same A
        candidates = []

        # (n,gamma)
        ng_product = f"{element}{mass_a + 1}"
        candidates.append(("(n,g)", ng_product, target_iso))

        # (n,p): product has Z-1, same A
        np_z = target_z - 1
        np_sym = z_to_sym.get(np_z)
        if np_sym:
            np_product = f"{np_sym}{mass_a}"
            candidates.append(("(n,p)", np_product, target_iso))

        for rxn, product_iso, tgt in candidates:
            # Cross-sections (thermal + fast) -- use cache if available
            if chain_cache and (tgt, rxn, "thermal") in chain_cache:
                sigma_th = chain_cache[(tgt, rxn, "thermal")]
            else:
                sigma_th = get_cross_section(xs_lut, tgt, rxn, "thermal")
            if not np.isfinite(sigma_th) or sigma_th <= 0:
                sigma_th = 0.0

            if chain_cache and (tgt, rxn, "fast") in chain_cache:
                sigma_fast = chain_cache[(tgt, rxn, "fast")]
            else:
                sigma_fast = get_cross_section(xs_lut, tgt, rxn, "fast")
            if not np.isfinite(sigma_fast) or sigma_fast <= 0:
                sigma_fast = 0.0

            if sigma_th == 0.0 and sigma_fast == 0.0:
                continue

            # Product half-life
            hl = get_half_life(product_iso)
            if hl is None or hl <= 0:
                prod_entry = chain_lut.get(product_iso, {})
                hl = prod_entry.get("half_life_s")
                if hl is None or hl <= 0:
                    continue

            if hl < HL_MIN or hl > HL_MAX:
                continue

            # Gamma lines for the product
            energies, intensities = fetch_expected_lines(
                product_iso, gamma_db, hl=hl, br_cutoff=0.1,
                energy_range=(50, 3000),
            )
            if not energies or not intensities:
                continue

            # Best gamma line: BR × efficiency
            br_max_pct = max(intensities)
            br_max = min(br_max_pct / 100.0, 1.0)
            best_idx = intensities.index(br_max_pct)
            gamma_keV = energies[best_idx]

            if br_max <= 0:
                continue

            # Flux-weighted rate proxy (same formula as ParentRateProxy)
            xs_eff = (phi_th * sigma_th + phi_fast * sigma_fast) / phi_sum
            rate_proxy = theta * xs_eff

            # Detector efficiency at this gamma energy
            eff = _get_efficiency(eff_func, gamma_keV)

            # Timing factor
            s_timing = _compute_s_timing(hl, irr_time_s, decay_time_s, count_time_s)

            # Pathway FOM
            pw_fom = rate_proxy * br_max * eff * s_timing

            if pw_fom > 0:
                pathways.append(PathwayFOM(
                    target=tgt,
                    product=product_iso,
                    reaction=rxn,
                    sigma_th=sigma_th,
                    sigma_fast=sigma_fast,
                    abundance=theta,
                    br_max=br_max,
                    half_life_s=hl,
                    gamma_keV=gamma_keV,
                    efficiency=eff,
                    s_timing=s_timing,
                    fom=pw_fom,
                ))

    if not pathways:
        return None

    total_fom = sum(p.fom for p in pathways)
    return DynamicFOM(element=element, fom=total_fom, pathways=pathways)


def compute_all_fom(
    elements: List[str],
    xs_lut: Any,
    abund_dict: Dict[str, float],
    gamma_db: Any,
    chain_lut: dict,
    eff_func: Any = None,
    phi_th: float = 1e12,
    phi_fast: float = 1e11,
    irr_time_s: float = 7200.0,
    decay_time_s: float = 3600.0,
    count_time_s: float = 7200.0,
    chain_cache: Optional[Dict[tuple, float]] = None,
) -> Dict[str, DynamicFOM]:
    """
    Compute FOM for a list of elements. Returns {element: DynamicFOM}.

    Parameters
    ----------
    chain_cache : dict, optional
        Pre-computed XS lookups from expand_parent_hypotheses(), keyed by
        (parent_isotope, reaction, energy) -> float. Avoids redundant
        get_cross_section() calls for isotopes already processed during
        hypothesis expansion.
    """
    results = {}
    for elt in elements:
        if elt in NOBLE_GASES_SET or elt in PURE_BETA_ELEMENTS:
            continue
        fom = compute_element_fom(
            elt, xs_lut, abund_dict, gamma_db, chain_lut,
            eff_func=eff_func, phi_th=phi_th, phi_fast=phi_fast,
            irr_time_s=irr_time_s, decay_time_s=decay_time_s,
            count_time_s=count_time_s,
            chain_cache=chain_cache,
        )
        if fom is not None:
            results[elt] = fom
    return results


def compute_detection_limit_proxy(
    fom: DynamicFOM,
    flux_n_cm2_s: float = 1e12,
    irrad_time_s: float = 7200.0,
    count_time_s: float = 7200.0,
    sample_mass_g: float = 0.25,
    min_counts: float = 50.0,
) -> float:
    """
    Estimate approximate detection limit (ppm) from a DynamicFOM.

    Uses the best pathway's parameters:
        DL ~ (min_counts × A) / (N_A × σ_eff × θ × BR × ε × Φ × m × S_timing × t_count)

    This is a rough proxy for scoring — NOT for reporting.
    """
    pw = fom.best
    if pw is None or pw.br_max <= 0 or (pw.sigma_th <= 0 and pw.sigma_fast <= 0):
        return float("inf")

    N_A = 6.022e23
    import re as _re
    try:
        mass_match = _re.search(r'\d+', pw.target)
        A_target = float(mass_match.group()) if mass_match else 100.0
    except (AttributeError, ValueError):
        A_target = 100.0

    rate = (
        N_A * pw.sigma_th * 1e-24  # barns → cm²
        * pw.abundance
        * pw.br_max
        * pw.efficiency
        * flux_n_cm2_s
        * sample_mass_g
    ) / A_target

    if rate <= 0:
        return float("inf")

    s_timing = pw.s_timing if pw.s_timing > 0 else 1e-20

    dl_g_per_g = min_counts / (rate * s_timing * count_time_s)
    dl_ppm = dl_g_per_g * 1e6

    return max(dl_ppm, 1e-8)


def build_dynamic_priors(
    config: Any,
    xs_lut: Any,
    abund_dict: Dict[str, float],
    gamma_db: Any,
    chain_lut: dict,
    eff_func: Any = None,
    conc_ranges: Optional[Dict[str, Dict[str, Any]]] = None,
    sigmoid_k: float = 1.8,
    chain_cache: Optional[Dict[tuple, float]] = None,
) -> Tuple[Dict[str, float], Dict[str, DynamicFOM]]:
    """
    Build matrix priors dynamically from live pipeline nuclear data.

    Computes FOM for each element found in the CRM concentration data
    for the configured matrix type, then estimates detection limits
    and maps to S_matrix via sigmoid.

    Parameters
    ----------
    config : NAAConfig
        Must have .sample_matrix, .flux_thermal, .flux_fast, .irr_start,
        .irr_stop attributes for experiment-specific FOM computation.
    xs_lut : pd.DataFrame
        Cross-section lookup table.
    abund_dict : dict
        Abundance dictionary.
    gamma_db : pd.DataFrame
        Gamma-ray database.
    chain_lut : dict
        Decay chain LUT.
    eff_func : callable, optional
        Detector efficiency function ε(E_keV).
    conc_ranges : dict, optional
        Pre-built {element: {typical_ppm, ...}}. If None, built from
        CRM_REGISTRY via generate_matrix_luts.
    sigmoid_k : float
        Sigmoid steepness (default 1.8).
    chain_cache : dict, optional
        Pre-computed XS lookups from expand_parent_hypotheses(), keyed by
        (parent_isotope, reaction, energy) -> float. Passed through to
        compute_all_fom() to skip redundant get_cross_section() calls.

    Returns
    -------
    (priors, fom_table)
        priors: {element: float} — same format as JSON LUT profiles
        fom_table: {element: DynamicFOM} — for diagnostics
    """
    matrix_type = getattr(config, "sample_matrix", "none")

    # Extract experiment parameters from config
    phi_th = getattr(config, "flux_thermal", 1e12) or 1e12
    phi_fast = getattr(config, "flux_fast", 1e11) or 1e11

    # Irradiation time from config timestamps
    irr_time_s = 7200.0  # 2h default
    try:
        from datetime import datetime
        t0 = getattr(config, "irr_start", None)
        t1 = getattr(config, "irr_stop", None)
        if t0 and t1:
            if isinstance(t0, str):
                t0 = datetime.fromisoformat(t0)
            if isinstance(t1, str):
                t1 = datetime.fromisoformat(t1)
            dt = (t1 - t0).total_seconds()
            if dt > 0:
                irr_time_s = dt
    except Exception:
        pass

    # Get concentration ranges if not provided
    if conc_ranges is None:
        try:
            from generate_matrix_luts import (
                build_concentration_ranges,
                _add_synthetic_ranges,
            )
            conc_ranges = build_concentration_ranges(matrix_type)
            conc_ranges = _add_synthetic_ranges(conc_ranges, matrix_type)
        except (ImportError, Exception) as exc:
            logger.warning(f"Could not build concentration ranges: {exc}")
            conc_ranges = {}

    if not conc_ranges:
        logger.info("No concentration ranges available — returning empty dynamic priors")
        return {}, {}

    # Collect all elements from concentration data
    elements = list(conc_ranges.keys())

    # Compute FOM for each element using actual experiment parameters
    fom_table = compute_all_fom(
        elements, xs_lut, abund_dict, gamma_db, chain_lut,
        eff_func=eff_func, phi_th=phi_th, phi_fast=phi_fast,
        irr_time_s=irr_time_s,
        chain_cache=chain_cache,
    )

    # Build priors
    priors: Dict[str, float] = {}

    # Noble gases → 0.00
    for ng in NOBLE_GASES_SET:
        priors[ng] = 0.00

    for elt in elements:
        if elt in NOBLE_GASES_SET:
            continue

        # Pure beta emitters
        if elt in PURE_BETA_ELEMENTS:
            priors[elt] = 0.10 if elt in conc_ranges else 0.02
            continue

        typical_ppm = conc_ranges[elt].get("typical_ppm", 0)
        if typical_ppm <= 0:
            priors[elt] = 0.05
            continue

        if elt not in fom_table:
            # Element has CRM data but no NAA pathway found
            priors[elt] = 0.30 if elt in conc_ranges else 0.10
            continue

        # Compute detection limit from dynamic FOM
        dl_ppm = compute_detection_limit_proxy(fom_table[elt])
        if dl_ppm == float("inf"):
            priors[elt] = 0.30
            continue

        # Sigmoid mapping
        log_ratio = math.log10(typical_ppm) - math.log10(dl_ppm)
        prior = _sigmoid(log_ratio, k=sigmoid_k)

        # High-concentration boost
        if typical_ppm > 50.0 and log_ratio > 0:
            prior = max(prior, 0.85)

        # CRM floor
        crm_floor = 0.15 if elt in conc_ranges else 0.02
        prior = max(crm_floor, min(1.00, prior))

        priors[elt] = round(prior, 2)

    logger.info(
        f"Dynamic priors computed: {len(priors)} elements, "
        f"{len(fom_table)} with FOM data"
    )

    return priors, fom_table
