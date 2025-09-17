import pandas as pd
import numpy as np
from becquerel.tools import nndc
import warnings

# Suppress warnings for more readable output
warnings.filterwarnings('ignore')


def find_potential_isotopes(gamma_energy, energy_tolerance=0.5):
    """
    Find potential isotopes for a given gamma energy.

    Parameters:
    -----------
    gamma_energy : float
        The energy of the gamma ray in keV
    energy_tolerance : float, optional
        The tolerance in keV for finding matches

    Returns:
    --------
    pandas.DataFrame
        Dataframe containing potential isotopes and their information
    """
    # Query the NNDC database for gamma rays of the specific energy
    try:
        # Use fetch_decay_radiation to get isotopes that emit gammas at the given energy
        df_decay = nndc.fetch_decay_radiation(
            e_range=(gamma_energy - energy_tolerance, gamma_energy + energy_tolerance),
            type='G'  # 'G' stands for gamma radiation
        )

        if df_decay.empty:
            print(f"No isotopes found for gamma energy {gamma_energy} keV ± {energy_tolerance} keV")
            return pd.DataFrame()

        # Keep only the columns we need
        cols_to_keep = ['parent', 'energy', 'intensity', 'parent_half_life']
        if all(col in df_decay.columns for col in cols_to_keep):
            df_decay = df_decay[cols_to_keep]
        else:
            # If columns are missing, select what's available
            available_cols = [col for col in cols_to_keep if col in df_decay.columns]
            df_decay = df_decay[available_cols]

        return df_decay

    except Exception as e:
        print(f"Error querying NNDC database: {e}")
        return pd.DataFrame()


def enrich_isotope_data(df_decay):
    """
    Enrich isotope data with wallet card information.

    Parameters:
    -----------
    df_decay : pandas.DataFrame
        Dataframe with decay radiation data

    Returns:
    --------
    pandas.DataFrame
        Enriched dataframe with wallet card information
    """
    if df_decay.empty:
        return df_decay

    # Get unique parent isotopes
    parents = df_decay['parent'].unique()

    # Collect wallet card data for each parent
    wallet_data = []
    for parent in parents:
        try:
            # Extract Z and A from parent name (e.g., "CO-60" -> Z=27, A=60)
            parts = parent.split('-')
            if len(parts) != 2:
                continue

            element = parts[0]
            mass_number = int(parts[1])

            # Fetch wallet card data
            wc_data = nndc.fetch_wallet_card(element=element, mass_number=mass_number)

            if not wc_data.empty:
                wallet_data.append(wc_data)
        except Exception as e:
            print(f"Error fetching wallet card data for {parent}: {e}")

    if not wallet_data:
        print("No wallet card data found for any isotope")
        return df_decay

    # Combine all wallet card data
    df_wallet = pd.concat(wallet_data, ignore_index=True)

    # Merge decay data with wallet card data
    df_enriched = pd.merge(
        df_decay,
        df_wallet,
        left_on='parent',
        right_on='nucleus',
        how='left'
    )

    return df_enriched


def is_in_decay_chain(isotope, decay_chains):
    """
    Check if an isotope is part of a common decay chain.

    Parameters:
    -----------
    isotope : str
        Isotope name (e.g., "CO-60")
    decay_chains : dict
        Dictionary mapping decay chain names to lists of isotopes

    Returns:
    --------
    bool
        True if the isotope is in a decay chain, False otherwise
    """
    for chain_name, chain_isotopes in decay_chains.items():
        if isotope in chain_isotopes:
            return True
    return False


def filter_isotopes(df_enriched, abundance_threshold=0.1, keep_decay_chains=True):
    """
    Filter isotopes based on natural abundance and decay chain membership.

    Parameters:
    -----------
    df_enriched : pandas.DataFrame
        Enriched dataframe with wallet card information
    abundance_threshold : float, optional
        The minimum natural abundance to keep (in percentage)
    keep_decay_chains : bool, optional
        Whether to keep isotopes that are part of common decay chains

    Returns:
    --------
    pandas.DataFrame
        Filtered dataframe
    """
    if df_enriched.empty:
        return df_enriched

    # Define common decay chains (U-238, Th-232, U-235)
    decay_chains = {
        'U-238': [
            'U-238', 'TH-234', 'PA-234M', 'PA-234', 'U-234',
            'TH-230', 'RA-226', 'RN-222', 'PO-218', 'PB-214',
            'BI-214', 'PO-214', 'PB-210', 'BI-210', 'PO-210', 'PB-206'
        ],
        'Th-232': [
            'TH-232', 'RA-228', 'AC-228', 'TH-228', 'RA-224',
            'RN-220', 'PO-216', 'PB-212', 'BI-212', 'PO-212',
            'TL-208', 'PB-208'
        ],
        'U-235': [
            'U-235', 'TH-231', 'PA-231', 'AC-227', 'TH-227', 'FR-223',
            'RA-223', 'RN-219', 'PO-215', 'PB-211', 'BI-211', 'TL-207',
            'PO-211', 'PB-207'
        ]
    }

    # Check if 'abundance' column exists
    has_abundance = 'abundance' in df_enriched.columns

    # Function to determine if an isotope should be kept
    def should_keep(row):
        # Always keep if it's in a decay chain and keep_decay_chains is True
        if keep_decay_chains and is_in_decay_chain(row['parent'], decay_chains):
            return True

        # Keep if abundance is above threshold
        if has_abundance and not pd.isna(row['abundance']):
            return row['abundance'] >= abundance_threshold

        # Default behavior: keep isotopes with unknown abundance
        # (This can be modified based on your requirements)
        return True

    # Apply the filter
    df_filtered = df_enriched[df_enriched.apply(should_keep, axis=1)]

    # Add a column to indicate why an isotope was kept
    if keep_decay_chains:
        df_filtered['kept_reason'] = df_filtered.apply(
            lambda row: 'In decay chain' if is_in_decay_chain(row['parent'], decay_chains) else
            (f'Abundance ≥ {abundance_threshold}%' if has_abundance and not pd.isna(row['abundance']) and row['abundance'] >= abundance_threshold else
                        'Unknown abundance'),
            axis=1
        )

    return df_filtered


def analyze_gamma_energy(gamma_energy, energy_tolerance=0.5, abundance_threshold=0.1, keep_decay_chains=True):
    """
    Analyze a gamma energy to find and filter potential source isotopes.

    Parameters:
    -----------
    gamma_energy : float
        The energy of the gamma ray in keV
    energy_tolerance : float, optional
        The tolerance in keV for finding matches
    abundance_threshold : float, optional
        The minimum natural abundance to keep (in percentage)
    keep_decay_chains : bool, optional
        Whether to keep isotopes that are part of common decay chains

    Returns:
    --------
    pandas.DataFrame
        Filtered dataframe of potential isotopes
    """
    # Find potential isotopes
    print(f"Searching for isotopes with gamma energy {gamma_energy} keV ± {energy_tolerance} keV")
    df_decay = find_potential_isotopes(gamma_energy, energy_tolerance)

    if df_decay.empty:
        return df_decay

    # Enrich with wallet card data
    print("Enriching isotope data with wallet card information...")
    df_enriched = enrich_isotope_data(df_decay)

    # Filter isotopes
    print(f"Filtering isotopes (abundance threshold: {
          abundance_threshold}%, keep decay chains: {keep_decay_chains})...")
    df_filtered = filter_isotopes(df_enriched, abundance_threshold, keep_decay_chains)

    # Print summary
    total_isotopes = len(df_decay['parent'].unique())
    kept_isotopes = len(df_filtered['parent'].unique())
    print(f"Found {total_isotopes} potential isotopes, kept {kept_isotopes} after filtering")

    return df_filtered


# Example usage
if __name__ == "__main__":
    # Example: analyze gamma peak at 1460.8 keV (K-40)
    result = analyze_gamma_energy(
        gamma_energy=1460.8,
        energy_tolerance=1.0,
        abundance_threshold=0.01,
        keep_decay_chains=True
    )

    if not result.empty:
        # Display results
        print("\nPotential isotopes:")
        print(result[['parent', 'energy', 'intensity', 'half_life', 'abundance', 'kept_reason']].to_string(index=False))
