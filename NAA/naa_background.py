import numpy as np
import pandas as pd

# Define background isotopes at the module level
background_isotopes = [
    {'name': 'PA234M', 'energy': [1001.03, 766.38], 'br': [0.00837, 0.00294]},
    {'name': 'TH234', 'energy': [112.81], 'br': [0.00277]},
    {'name': 'RA226', 'energy': [186.211], 'br': [0.0359]},
    {'name': 'PB214',
     'energy': [351.932, 295.224, 241.997, 53.2275, 785.96, 839.04, 258.87, 274.8, 487.09, 580.13, 480.43, 462, 533.66],
     'br': [0.376, 0.193, 0.0743, 0.012, 0.0107, 0.00587, 0.00524, 0.00474, 0.00422, 0.00352, 0.0032, 0.00221, 0.00186]},
    {'name': 'BI214',
     'energy': [609.312, 1764.494, 1120.287, 1238.11, 2204.21, 768.356, 1377.669, 934.061, 1729.595, 1407.98, 1509.228,
                1847.42, 1155.19, 2447.86, 665.453, 1280.96, 1401.5, 806.174, 1661.28, 2118.55, 1385.31, 1583.22,
                703.11, 1207.68, 719.86, 1538.5, 388.88, 964.08, 1838.36, 1051.96, 386.77, 786.1, 2293.4, 454.77,
                1069.96, 1594.73, 1133.66, 1599.31, 1873.16, 1683.99],
     'br': [0.461, 0.154, 0.151, 0.0579, 0.0508, 0.0494, 0.04, 0.0303, 0.0292, 0.0215, 0.0211, 0.0211, 0.0163, 0.0157,
            0.0146, 0.0143, 0.0127, 0.0122, 0.0115, 0.0114, 0.00757, 0.0069, 0.00472, 0.00451, 0.00379, 0.00376,
            0.0037, 0.00362, 0.0036, 0.00315, 0.0031, 0.0031, 0.00305, 0.003, 0.00275, 0.0025, 0.00248, 0.0023,
            0.00219, 0.00216]},
    {'name': 'U235', 'energy': [185.712, 143.764, 163.358, 205.309, 109.16, 202.111, 194.94, 182.52, 279.5, 221.399],
     'br': [0.572, 0.1096, 0.0508, 0.0501, 0.0154, 0.0108, 0.0063, 0.0034, 0.0027, 0.0012]},
    # Additional isotopes here...
]

def background_iso(iso_name):
    """
    Check if a given isotope name belongs to the list of background isotopes.

    Parameters:
        iso_name (str): Name of the isotope to check.

    Returns:
        bool: True if the isotope is a background isotope, False otherwise.
    """
    for bg_iso in background_isotopes:
        if iso_name == bg_iso['name']:
            return True
    return False

def background(energy, deltae=1):
    """
    Identify background isotopes based on a given energy and tolerance.

    Parameters:
        energy (float): The gamma energy to match.
        deltae (float): The energy tolerance in keV.

    Returns:
        tuple: Three lists containing:
            - Names of matching background isotopes.
            - Matching gamma energies.
            - Branching ratios for the matching gamma energies.
    """
    identified_isotopes = []
    identified_isotopes_energy = []
    identified_isotopes_br = []

    # Loop through background isotopes and check for matches
    for bg_iso in background_isotopes:
        for e, br in zip(bg_iso['energy'], bg_iso['br']):
            br = float(br)  # Ensure branching ratio is a float
            if np.isclose(energy, e, atol=deltae) and br >= 0.01:
                identified_isotopes.append(bg_iso['name'])
                identified_isotopes_energy.append(e)
                identified_isotopes_br.append(br)

    return identified_isotopes, identified_isotopes_energy, identified_isotopes_br

def add_background_candidates(
    df: pd.DataFrame,
    tolerance: float = 1.0
) -> pd.DataFrame:
    """
    Mark or append any background isotopes whose lines match DetectedEnergies.
    Sets df['is_background']=True where appropriate.
    """
    df['is_background'] = False
    for bg in background_isotopes:
        for energy in bg['energy']:
            mask = df['DetectedEnergies'].apply(
                lambda lst: any(abs(e - energy) <= tolerance for e in lst)
            )
            df.loc[mask, 'is_background'] = True
    return df
