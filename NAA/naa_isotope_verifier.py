from naa_Isotopic_Abundance import natural_isotope_dict
import naa_np_reactions as npr
import pandas as pd

def isotope_verifier(nndc_info):
    nndc_info_verified_isotope = []
    nndc_info_verified_energy = []
    nndc_info_verified_br = []

    # Required columns that each DataFrame must have
    required_columns = ['Element', 'A', 'Radiation Energy (keV)', 'Radiation Intensity (%)']

    # Iterate over each energy's returned NNDC data
    for idx, df in enumerate(nndc_info):
        # Verify df is a valid DataFrame and not empty
        if not isinstance(df, pd.DataFrame) or df.empty:
            print(f"Verification failed for energy index {idx} due to missing or empty DataFrame. Skipping.")
            continue

        # Ensure all required columns are present
        if not all(key in df.columns for key in required_columns):
            print(f"Verification failed for energy index {idx} due to missing columns. Required keys: {required_columns}. Skipping.")
            continue

        element_list = df['Element']
        atomic_number_list = df['A']
        energy_emitted_list = []
        br_list = []
        isotope_list = []

        # Iterate over the rows in the DataFrame
        for j in range(len(df)):
            try:
                isotope = str(element_list.iloc[j]) + str(atomic_number_list.iloc[j])
                np_parent = npr.np_reaction(isotope)
                n_gamma_parent = str(element_list.iloc[j]) + str(atomic_number_list.iloc[j] - 1)

                energy_emitted = df['Radiation Energy (keV)'].iloc[j]
                br = df['Radiation Intensity (%)'].iloc[j]

                # Check if isotope is naturally occurring or a neutron-proton reaction parent
                if n_gamma_parent in natural_isotope_dict or np_parent in natural_isotope_dict:
                    isotope_list.append(isotope)
                    energy_emitted_list.append(energy_emitted)
                    br_list.append(br)
            except KeyError as e:
                print(f"KeyError: {e} when processing row {j} of energy index {idx}. Skipping this row.")
            except Exception as e:
                print(f"Unexpected error: {e} when processing row {j} of energy index {idx}. Skipping this row.")

        nndc_info_verified_isotope.append(isotope_list)
        nndc_info_verified_energy.append(energy_emitted_list)
        nndc_info_verified_br.append(br_list)

    return nndc_info_verified_isotope, nndc_info_verified_energy, nndc_info_verified_br
