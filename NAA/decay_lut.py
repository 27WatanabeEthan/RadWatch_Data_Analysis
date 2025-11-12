"""
decay_lut.py
───────────────────────────────
Lookup table for radioactive decay relationships
used in neutron activation analysis (NAA).

Includes both:
    - isomeric transitions (IT)
    - beta-minus decays (b-)
and a few functional chains (e.g., Mo99 → Tc99m → Tc99).

All keys and values are normalized simple strings ("b-" not β).
"""

DECAY_LUT = {
    # --- Molybdenum / Technetium chain ---
    "Mo99":   {"daughter": "Tc99m", "mode": "b-"},
    "Tc99m":  {"daughter": "Tc99",  "mode": "IT"},
    "Tc99":   {"daughter": "Ru99",  "mode": "b-"},

    # --- Gold / Mercury ---
    "Au198m": {"daughter": "Au198", "mode": "IT"},
    "Au198":  {"daughter": "Hg198", "mode": "b-"},

    # --- Tungsten / Rhenium chain ---
    "W187m":  {"daughter": "W187",  "mode": "IT"},
    "W188":   {"daughter": "Re188m", "mode": "b-"},
    "Re188m": {"daughter": "Re188", "mode": "IT"},
    "Re189":  {"daughter": "Os189", "mode": "b-"},

    # --- Silver / Cadmium region ---
    "Ag108m": {"daughter": "Ag108", "mode": "IT"},
    "Ag110m": {"daughter": "Ag110", "mode": "IT"},
    "Pd109":  {"daughter": "Ag109m", "mode": "b-"},

    # --- Niobium / Molybdenum ---
    "Nb95m":  {"daughter": "Nb95", "mode": "IT"},
    "Nb95":   {"daughter": "Mo95", "mode": "b-"},

    # --- Indium / Tin / Antimony ---
    "In114m": {"daughter": "In114", "mode": "IT"},
    "In115m": {"daughter": "In115", "mode": "IT"},
    "In116m": {"daughter": "In116", "mode": "IT"},
    "Sn123m": {"daughter": "Sn123", "mode": "IT"},
    "Sn125":  {"daughter": "Sb125", "mode": "b-"},
    "Sn127":  {"daughter": "Sb127", "mode": "b-"},
    "Sb125":  {"daughter": "Te125m", "mode": "b-"},
    "Sb126m": {"daughter": "Sb126", "mode": "IT"},
    "Sb127":  {"daughter": "Te127m", "mode": "b-"},

    # --- Barium / Cesium ---
    "Ba131m": {"daughter": "Ba131", "mode": "IT"},
    "Ba131":  {"daughter": "Cs131", "mode": "b-"},
    "Cs136":  {"daughter": "Ba136", "mode": "b-"},

    # --- Lighter region ---
    "Br82m":  {"daughter": "Br82", "mode": "IT"},
    "Br83":   {"daughter": "Kr83m", "mode": "b-"},
    "Kr85m":  {"daughter": "Kr85", "mode": "IT"},
    "Kr87m":  {"daughter": "Kr87", "mode": "IT"},
    "Rb86m":  {"daughter": "Rb86", "mode": "IT"},
    "Y90m":   {"daughter": "Y90",  "mode": "IT"},
    "Y91m":   {"daughter": "Y91",  "mode": "IT"},
    "Zr97m":  {"daughter": "Zr97", "mode": "IT"},

    # --- Heavy / rare-earth isomers ---
    "Sm153m": {"daughter": "Sm153", "mode": "IT"},
    "Eu152m": {"daughter": "Eu152", "mode": "IT"},
    "Eu154m": {"daughter": "Eu154", "mode": "IT"},
    "Gd153m": {"daughter": "Gd153", "mode": "IT"},
    "Tb160m": {"daughter": "Tb160", "mode": "IT"},
    "Ho166m": {"daughter": "Ho166", "mode": "IT"},
    "Dy166m": {"daughter": "Dy166", "mode": "IT"},
    "Lu177m": {"daughter": "Lu177", "mode": "IT"},
    "Ta182m": {"daughter": "Ta182", "mode": "IT"},
    "Ir192m": {"daughter": "Ir192", "mode": "IT"},
    "Ir192":  {"daughter": "Pt192", "mode": "b-"},
    "Pt199m": {"daughter": "Pt199", "mode": "IT"},
    "Pt199":  {"daughter": "Au199", "mode": "b-"},
}

# make reverse lookup
_REVERSE_LUT = {v["daughter"]: k for k, v in DECAY_LUT.items()}


def get_decay_parent(isotope: str) -> str | None:
    if not isinstance(isotope, str):
        return None
    key = isotope.strip().replace("-", "").capitalize()
    return _REVERSE_LUT.get(key)


def get_decay_daughter(isotope: str) -> str | None:
    if not isinstance(isotope, str):
        return None
    key = isotope.strip().replace("-", "").capitalize()
    entry = DECAY_LUT.get(key)
    return entry["daughter"] if entry else None


def get_decay_mode(isotope: str) -> str | None:
    """Returns the decay mode (e.g. 'b-', 'IT') for a given isotope."""
    if not isinstance(isotope, str):
        return None
    key = isotope.strip().replace("-", "").capitalize()
    entry = DECAY_LUT.get(key)
    return entry["mode"] if entry else None
