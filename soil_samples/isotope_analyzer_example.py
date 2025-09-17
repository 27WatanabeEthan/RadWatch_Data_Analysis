import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from isotope_filter import analyze_gamma_energy, find_potential_isotopes, enrich_isotope_data, filter_isotopes
import warnings

# Suppress warnings for more readable output
warnings.filterwarnings('ignore')

def analyze_multiple_gamma_peaks(gamma_energies, energy_tolerance=0.5, abundance_threshold=0.01, keep_decay_chains=True):
    """
    Analyze multiple gamma peaks to determine potential source isotopes.
    
    Parameters:
    -----------
    gamma_energies : list
        List of gamma ray energies in keV
    energy_tolerance : float, optional
        The tolerance in keV for finding matches
    abundance_threshold : float, optional
        The minimum natural abundance to keep (in percentage)
    keep_decay_chains : bool, optional
        Whether to keep isotopes that are part of common decay chains
        
    Returns:
    --------
    dict
        Dictionary mapping gamma energies to dataframes of potential isotopes
    """
    results = {}
    
    for energy in gamma_energies:
        print(f"\n{'='*50}")
        print(f"Analyzing gamma peak at {energy} keV")
        print(f"{'='*50}")
        
        result = analyze_gamma_energy(
            gamma_energy=energy,
            energy_tolerance=energy_tolerance,
            abundance_threshold=abundance_threshold,
            keep_decay_chains=keep_decay_chains
        )
        
        results[energy] = result
    
    return results

def find_common_isotopes(results):
    """
    Find isotopes that explain multiple gamma peaks.
    
    Parameters:
    -----------
    results : dict
        Dictionary mapping gamma energies to dataframes of potential isotopes
        
    Returns:
    --------
    pandas.DataFrame
        Dataframe of isotopes that explain multiple gamma peaks
    """
    # Collect all unique isotopes across all gamma peaks
    all_isotopes = set()
    isotope_counts = {}
    
    for energy, df in results.items():
        if df.empty:
            continue
            
        isotopes = set(df['parent'].unique())
        all_isotopes.update(isotopes)
        
        for isotope in isotopes:
            if isotope in isotope_counts:
                isotope_counts[isotope].append(energy)
            else:
                isotope_counts[isotope] = [energy]
    
    # Create a dataframe of isotopes and the gamma peaks they explain
    data = []
    for isotope, energies in isotope_counts.items():
        data.append({
            'isotope': isotope,
            'num_peaks_explained': len(energies),
            'explained_peaks': ', '.join([f"{e:.1f}" for e in energies])
        })
    
    df_common = pd.DataFrame(data)
    
    # Sort by number of peaks explained (descending)
    if not df_common.empty:
        df_common = df_common.sort_values('num_peaks_explained', ascending=False).reset_index(drop=True)
    
    return df_common

def visualize_results(results, common_isotopes):
    """
    Visualize the analysis results.
    
    Parameters:
    -----------
    results : dict
        Dictionary mapping gamma energies to dataframes of potential isotopes
    common_isotopes : pandas.DataFrame
        Dataframe of isotopes that explain multiple gamma peaks
    """
    # 1. Plot isotope counts by gamma energy
    plt.figure(figsize=(12, 6))
    
    energies = list(results.keys())
    counts = [len(df['parent'].unique()) if not df.empty else 0 for df in results.values()]
    
    plt.bar(energies, counts)
    plt.xlabel('Gamma Energy (keV)')
    plt.ylabel('Number of Potential Isotopes')
    plt.title('Number of Potential Isotopes by Gamma Energy')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.xticks(energies)
    
    # Add count labels above bars
    for i, count in enumerate(counts):
        plt.text(energies[i], count + 0.5, str(count), ha='center')
    
    plt.tight_layout()
    plt.savefig('isotope_counts_by_energy.png')
    plt.close()
    
    # 2. Plot top isotopes that explain multiple peaks
    if not common_isotopes.empty and len(common_isotopes) > 0:
        plt.figure(figsize=(12, 6))
        
        # Take top 10 or less
        top_n = min(10, len(common_isotopes))
        top_isotopes = common_isotopes.head(top_n)
        
        plt.barh(top_isotopes['isotope'], top_isotopes['num_peaks_explained'])
        plt.xlabel('Number of Gamma Peaks Explained')
        plt.ylabel('Isotope')
        plt.title('Top Isotopes Explaining Multiple Gamma Peaks')
        plt.grid(axis='x', linestyle='--', alpha=0.7)
        
        # Add count labels next to bars
        for i, count in enumerate(top_isotopes['num_peaks_explained']):
            plt.text(count + 0.1, i, str(count), va='center')
        
        plt.tight_layout()
        plt.savefig('top_isotopes.png')
        plt.close()

def main():
    """
    Main function to demonstrate the isotope analysis workflow.
    """
    print("Starting gamma peak analysis workflow")
    
    # List of gamma energies to analyze (in keV)
    # These are common gamma peaks from various sources
    gamma_energies = [
        661.7,     # Cs-137
        1173.2,    # Co-60
        1332.5,    # Co-60
        1460.8,    # K-40
        2614.5     # Tl-208 (Th-232 decay chain)
    ]
    
    # Analysis parameters
    energy_tolerance = 1.0   # keV
    abundance_threshold = 0.001  # %
    keep_decay_chains = True
    
    # Analyze each gamma peak
    results = analyze_multiple_gamma_peaks(
        gamma_energies=gamma_energies,
        energy_tolerance=energy_tolerance,
        abundance_threshold=abundance_threshold,
        keep_decay_chains=keep_decay_chains
    )
    
    # Find isotopes that explain multiple peaks
    print("\nFinding isotopes that explain multiple gamma peaks...")
    common_isotopes = find_common_isotopes(results)
    
    if not common_isotopes.empty:
        print("\nIsotopes explaining multiple gamma peaks:")
        print(common_isotopes.to_string(index=False))
        
        # Print the most likely source
        top_isotope = common_isotopes.iloc[0]['isotope']
        num_peaks = common_isotopes.iloc[0]['num_peaks_explained']
        print(f"\nMost likely source: {top_isotope} (explains {num_peaks} gamma peaks)")
    else:
        print("\nNo isotopes found that explain multiple gamma peaks.")
    
    # Visualize the results
    try:
        print("\nGenerating visualizations...")
        visualize_results(results, common_isotopes)
        print("Visualizations saved as 'isotope_counts_by_energy.png' and 'top_isotopes.png'")
    except Exception as e:
        print(f"Error generating visualizations: {e}")
    
    print("\nAnalysis complete!")

if __name__ == "__main__":
    main()
