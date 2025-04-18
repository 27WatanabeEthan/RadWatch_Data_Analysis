import numpy as np
import pandas as pd
from becquerel.tools import nndc
from pandas import DataFrame
import uncertainties
from uncertainties import ufloat
from itertools import chain
from operator import itemgetter
from scipy.optimize import lsq_linear
import naa_isotope_verifier
import naa_peak_effects
import naa_background
# Import any other necessary modules

def naa_isotope_analyzer(
    energies,
    counts_dict,
    sample_spec,
    eff_func,
    half_life_cut=0,
    branching_ratio_cut=0,
    deltae=2.0,
    peak_detection_threshold=0.5,
    verbose=True,
    num_simulations=1000,
):
    """
    Analyzes isotopes based on provided energy peaks, applying a peak detection threshold,
    and calculates their activities by solving a system of equations.

    Parameters:
        energies (list or np.array): List of detected energy peaks.
        counts_dict (dict): Dictionary of counts and uncertainties for each energy.
        sample_spec (Spectrum): The sample Spectrum object with counts and livetime.
        eff_func (Efficiency): An Efficiency object with methods to get efficiency and uncertainty.
        half_life_cut (float): Minimum half-life in seconds for isotopes to consider.
        branching_ratio_cut (float): Minimum branching ratio percentage for decay modes.
        deltae (float): Energy tolerance in keV for peak matching.
        peak_detection_threshold (float): Minimum fraction of significant peaks that must be detected.
        verbose (bool): If True, prints detailed debug information.
        num_simulations (int): Number of Monte Carlo simulations for uncertainty estimation.

    Returns:
        Tuple[DataFrame, DataFrame]: A tuple containing two pandas DataFrames:
            - df_all: All detected isotopes, including background isotopes.
            - df_interesting: Detected isotopes excluding background isotopes.
        Both DataFrames include identified isotopes, their energies, branching ratios,
        counts, count uncertainties, activity, and activity uncertainties.
    """

    # Ensure energies are floats
    energies = [float(e) for e in energies]

    # Identify 511 keV annihilation peak, mark it but do not remove it
    annihilation_peak_indices = [idx for idx, e in enumerate(energies) if np.isclose(e, 511.0, atol=deltae)]
    has_annihilation_peak = len(annihilation_peak_indices) > 0

    # Handle peak effects: identify single and double escape peaks
    peak_effects_info = naa_peak_effects.peak_effects(energies, deltae=deltae)
    se_indices = peak_effects_info['single_escape_peak_index']
    de_indices = peak_effects_info['double_escape_peak_index']
    origin_indices_se = peak_effects_info['origin_index_se']
    origin_indices_de = peak_effects_info['origin_index_de']

    # Mark energies that are escape peaks
    is_escape_peak = [False] * len(energies)
    for idx in se_indices + de_indices:
        is_escape_peak[idx] = True

    # Initialize lists to store NNDC data for each energy
    nndc_info = []

    if verbose:
        print("Connecting to NNDC...")

    # Query NNDC for each energy
    hl_range = (half_life_cut, None)
    for idx, energy in enumerate(energies):
        energy_range = [energy - deltae, energy + deltae]
        try:
            nndc_data = nndc.fetch_decay_radiation(
                e_range=energy_range,
                t_range=hl_range,
                i_range=(branching_ratio_cut, None),
            )
        except Exception as e:
            nndc_data = pd.DataFrame()  # Empty DataFrame if query fails
            if verbose:
                print(f"NNDC query failed for energy {energy} keV: {e}")

        nndc_info.append(nndc_data)

    # Now, call isotope_verifier to verify isotopes
    verified_results = naa_isotope_verifier.isotope_verifier(nndc_info)

    # Initialize isotopes lists with empty lists
    isotopes = [[] for _ in energies]
    isotopes_energy = [[] for _ in energies]
    isotopes_br = [[] for _ in energies]

    idx_verified = 0  # Index in verified_results[0], [1], [2]
    for idx in range(len(energies)):
        df = nndc_info[idx]
        if df is None or df.empty:
            if verbose:
                print(f"No data for energy {energies[idx]} keV. Skipping.")
            # Leave isotopes[idx] as empty list
        else:
            if idx_verified < len(verified_results[0]):
                isotopes[idx] = verified_results[0][idx_verified]
                isotopes_energy[idx] = verified_results[1][idx_verified]
                isotopes_br[idx] = verified_results[2][idx_verified]
                idx_verified += 1
            else:
                if verbose:
                    print(f"No verified results for energy {energies[idx]} keV.")
                # Leave isotopes[idx] as empty list

    # Extract nominal values from uncertainties
    for i in range(len(isotopes)):
        for j in range(len(isotopes_energy[i])):
            try:
                if isinstance(isotopes_energy[i][j], uncertainties.UFloat):
                    isotopes_energy[i][j] = isotopes_energy[i][j].nominal_value
                if isinstance(isotopes_br[i][j], uncertainties.UFloat):
                    isotopes_br[i][j] = isotopes_br[i][j].nominal_value
            except:
                pass

    # Divide branching ratios by 100 to normalize
    for i in range(len(isotopes)):
        try:
            isotopes_br[i] = [br / 100.0 for br in isotopes_br[i]]
        except:
            pass

    # Include background isotopes
    background_isotopes = []
    background_isotopes_energy = []
    background_isotopes_br = []

    for idx, energy in enumerate(energies):
        # Get background isotopes for this energy
        bg_isotopes, bg_energies, bg_brs = naa_background.background(energy, deltae=deltae)

        # Handle cases where background returns None
        bg_isotopes = bg_isotopes or []
        bg_energies = bg_energies or []
        bg_brs = bg_brs or []

        background_isotopes.append(bg_isotopes)
        background_isotopes_energy.append(bg_energies)
        background_isotopes_br.append(bg_brs)

        # Combine with previously found isotopes
        if not isotopes[idx]:
            isotopes[idx] = bg_isotopes
            isotopes_energy[idx] = bg_energies
            isotopes_br[idx] = bg_brs
        else:
            isotopes[idx].extend(bg_isotopes)
            isotopes_energy[idx].extend(bg_energies)
            isotopes_br[idx].extend(bg_brs)

    # Check for escape peaks and include in isotopes list
    for idx in range(len(isotopes)):
        if idx in se_indices:
            index = se_indices.index(idx)
            try:
                isotopes[idx].extend(['SE:' + isotopes[origin_indices_se[index]][0]])
            except:
                isotopes[idx].extend(['SE Unidentified'])
                if verbose:
                    print("Unidentified SE associated with:", energies[origin_indices_se[index]])
        if idx in de_indices:
            index = de_indices.index(idx)
            try:
                isotopes[idx].extend(['DE:' + isotopes[origin_indices_de[index]][0]])
            except:
                isotopes[idx].extend(['DE Unidentified'])
                if verbose:
                    print("Unidentified DE associated with:", energies[origin_indices_de[index]])

    # Tally isotopes
    unpacked_isotopes = list(chain.from_iterable(isotopes))
    tally = [(i, unpacked_isotopes.count(i)) for i in set(unpacked_isotopes)]
    tally.sort(key=itemgetter(1), reverse=True)

    # Build DataFrame
    ordered_isotopes = []
    ordered_energies = []
    ordered_br = []

    for i in range(len(tally)):
        ordered_isotopes.append(tally[i][0])
        temp_energies = []
        temp_br = []

        for j in range(len(isotopes)):
            if tally[i][0] in isotopes[j]:
                temp_energies.append(energies[j])
                try:
                    index = isotopes[j].index(tally[i][0])
                    temp_br.append(isotopes_br[j][index])
                except:
                    temp_br.append(None)

        ordered_energies.append(temp_energies)
        ordered_br.append(temp_br)

    # Prepare DataFrames
    df_all = pd.DataFrame(columns=['isotopes', 'energies', 'branching_ratios'])
    df_interesting = pd.DataFrame(columns=['isotopes', 'energies', 'branching_ratios'])

    energy_range = (40, 3000)

    if verbose:
        print("Evaluating isotopes based on detected peaks and significant gamma lines...")

    background_isotopes_flat = [item for sublist in background_isotopes for item in sublist]

    for i, iso in enumerate(ordered_isotopes):
        try:
            iso_gammas = nndc.fetch_decay_radiation(
                nuc=iso,
                t_range=hl_range,
                i_range=(branching_ratio_cut, None),
                type='Gamma',
                e_range=energy_range
            )
        except:
            iso_gammas = pd.DataFrame()

        if iso_gammas.empty:
            if verbose:
                print(f"No gamma lines found for isotope {iso}. Skipping.")
            continue

        # Extract energies and branching ratios
        iso_energies = iso_gammas['Radiation Energy (keV)'].values
        iso_brs = iso_gammas['Radiation Intensity (%)'].values

        # Filter significant gamma lines based on branching_ratio_cut
        significant_indices = [idx for idx, br in enumerate(iso_brs) if br >= branching_ratio_cut]
        iso_energies = iso_energies[significant_indices]
        iso_brs = iso_brs[significant_indices]

        # Convert to numpy arrays for consistency
        iso_energies = np.array([e.nominal_value if isinstance(e, uncertainties.UFloat) else e for e in iso_energies])
        iso_brs = np.array([br.nominal_value if isinstance(br, uncertainties.UFloat) else br for br in iso_brs])

        # Count the number of significant gamma lines
        num_significant_peaks = len(iso_energies)

        # Count how many of these peaks are detected
        num_detected_peaks = 0
        for iso_e in iso_energies:
            for e in ordered_energies[i]:
                if np.isclose(iso_e, e, atol=deltae):
                    num_detected_peaks += 1
                    break

        # Calculate detection ratio
        if num_significant_peaks > 0:
            detection_ratio = num_detected_peaks / num_significant_peaks
        else:
            detection_ratio = 0

        # Remove 511 keV peak if present
        annihilation_peak = 511.0
        peak_mask = [not np.isclose(e, annihilation_peak, atol=deltae) for e in ordered_energies[i]]
        filtered_energies = [e for e, mask in zip(ordered_energies[i], peak_mask) if mask]
        filtered_brs = [br for br, mask in zip(ordered_br[i], peak_mask) if mask]

        if len(filtered_energies) == 0:
            continue

        # Prepare data for DataFrames
        isotope_data = {
            'isotopes': iso,
            'energies': filtered_energies,
            'branching_ratios': filtered_brs
        }

        # Add to df_all using pd.concat
        df_all = pd.concat([df_all, pd.DataFrame([isotope_data])], ignore_index=True)

        if detection_ratio >= peak_detection_threshold:
            # Add to df_interesting if not a background isotope
            if iso not in background_isotopes_flat:
                df_interesting = pd.concat([df_interesting, pd.DataFrame([isotope_data])], ignore_index=True)
        else:
            if verbose:
                print(f"Isotope {iso} does not meet the detection threshold (detection ratio: {detection_ratio:.2f}).")

    df_all = df_all.reset_index(drop=True)
    df_interesting = df_interesting.reset_index(drop=True)

    # Now, calculate activities for df_all and df_interesting
    if not df_all.empty:
        df_all = calculate_activities(df_all, counts_dict, sample_spec, eff_func, deltae=deltae, num_simulations=num_simulations, verbose=verbose)
    if not df_interesting.empty:
        df_interesting = calculate_activities(df_interesting, counts_dict, sample_spec, eff_func, deltae=deltae, num_simulations=num_simulations, verbose=verbose)

    # Return both DataFrames
    return df_all, df_interesting

def calculate_activities(df, counts_dict, sample_spec, eff_func, deltae=2.0, num_simulations=1000, verbose=True):
    """
    Calculates activities for isotopes in the DataFrame df, based on counts_dict, sample_spec, and eff_func.

    Parameters:
        df (DataFrame): DataFrame containing isotopes, energies, branching_ratios.
        counts_dict (dict): Dictionary of counts and uncertainties for each energy.
        sample_spec: The sample Spectrum object with counts and livetime.
        eff_func: An Efficiency object with methods to get efficiency and uncertainty.
        deltae (float): Energy tolerance in keV for peak matching.
        num_simulations (int): Number of Monte Carlo simulations for uncertainty estimation.
        verbose (bool): If True, prints detailed debug information.

    Returns:
        DataFrame: The input DataFrame df with additional columns for activities and uncertainties.
    """

    # Build list of unique energies in the data
    unique_energies = sorted(set(chain.from_iterable(df['energies'])))
    # Map energy to index
    energy_to_index = {e: idx for idx, e in enumerate(unique_energies)}

    # Prepare the net counts vector and uncertainties
    N = []
    N_unc = []

    # Prepare the mapping from energy to counts
    energy_counts = {}
    for energy in unique_energies:
        # Initialize net counts and uncertainty
        net_counts = 0
        net_counts_unc = 0

        # Check if this energy is in counts_dict
        counts_info = None
        for e_det in counts_dict:
            if np.isclose(e_det, energy, atol=deltae):
                counts_info = counts_dict[e_det]
                break

        if counts_info:
            net_counts = counts_info['counts']
            net_counts_unc = counts_info['uncertainty']
        else:
            # If we don't have counts for this energy, set counts to zero
            net_counts = 0
            net_counts_unc = 1.0  # Avoid division by zero

        energy_counts[energy] = {'counts': net_counts, 'uncertainty': net_counts_unc}

    # Now, build the N vector and N_unc vector
    for energy in unique_energies:
        N.append(energy_counts[energy]['counts'])
        N_unc.append(energy_counts[energy]['uncertainty'])

    N = np.array(N)
    N_unc = np.array(N_unc)

    # Build the M matrix
    num_energies = len(unique_energies)
    num_isotopes = len(df)
    M = np.zeros((num_energies, num_isotopes))

    for i, energy in enumerate(unique_energies):
        epsilon = eff_func.get_eff(energy)
        t = sample_spec.livetime

        for j in range(num_isotopes):
            iso_energies = df.at[j, 'energies']
            iso_brs = df.at[j, 'branching_ratios']

            # Check if isotope has a gamma line at this energy
            for e_iso, br_iso in zip(iso_energies, iso_brs):
                if np.isclose(e_iso, energy, atol=deltae):
                    I_gamma = br_iso
                    M[i, j] = epsilon * I_gamma * t
                    break  # Only one gamma line per isotope per energy

    # Handle zero uncertainties
    N_unc[N_unc == 0] = 1.0  # Replace zeros with 1.0 to avoid division by zero

    # Initialize arrays to store activities from simulations
    activities_simulations = np.zeros((num_simulations, num_isotopes))

    if verbose:
        print("Performing Monte Carlo simulations for activity uncertainties...")

    # Perform Monte Carlo simulations
    for sim in range(num_simulations):
        # Simulate net counts based on uncertainties
        N_simulated = np.random.normal(N, N_unc)
        N_simulated[N_simulated < 0] = 0  # Ensure counts are not negative

        # Solve the linear system using non-negative least squares
        # Weight the system by uncertainties
        W = np.diag(1 / N_unc)
        M_weighted = W @ M
        N_weighted = W @ N_simulated

        result = lsq_linear(M_weighted, N_weighted, bounds=(0, np.inf))

        # Store the activities from this simulation
        activities_simulations[sim, :] = result.x

    # Calculate mean activities and uncertainties
    activities_mean = np.mean(activities_simulations, axis=0)
    activities_unc = np.std(activities_simulations, axis=0)

    # Add activities to the DataFrame
    df['activity'] = activities_mean
    df['activity_unc'] = activities_unc

    # Add counts and uncertainties for each isotope
    df['counts'] = [[] for _ in range(len(df))]
    df['counts_unc'] = [[] for _ in range(len(df))]

    # For each isotope, collect counts and uncertainties for its gamma lines
    for idx in range(num_isotopes):
        iso_energies = df.at[idx, 'energies']
        counts_list = []
        counts_unc_list = []
        for e_iso in iso_energies:
            # Match energy within deltae tolerance
            matched = False
            for e_det in counts_dict:
                if np.isclose(e_det, e_iso, atol=deltae):
                    counts_info = counts_dict[e_det]
                    counts_list.append(counts_info['counts'])
                    counts_unc_list.append(counts_info['uncertainty'])
                    matched = True
                    break
            if not matched:
                counts_list.append(0)
                counts_unc_list.append(1.0)  # Default uncertainty

        df.at[idx, 'counts'] = counts_list
        df.at[idx, 'counts_unc'] = counts_unc_list

    return df
