import numpy as np
import matplotlib.pyplot as plt

class SideBand:
    def __init__(self, spec, env_bg, e_peaks, sub_type):
        """
        Initializes the SideBand object to calculate net counts using the sideband method.

        Parameters:
        - spec: The raw sample spectrum (foreground).
        - env_bg: The environmental background spectrum (reference background).
        - e_peaks: List of energy peaks to analyze (in keV).
        - sub_type: 0 for no environmental background subtraction, 1 for subtraction.
        """
        self.spec = spec
        self.env_bg = env_bg
        self.sub_type = sub_type
        if sub_type == 0:
            self.bgsub = self.spec
        else:
            self.bgsub = self.spec - self.env_bg
        self.target_peaks = e_peaks
        self.sideband_pars = {
            f"{peak}": [peak, 5, [[-2, -1], [-0.5, 0.5], [1, 2]], [[-2, -1], [-0.5, 0.5], [1, 2]]]
            for peak in e_peaks
        }

    def set_sideband(self, peak_energy, delta_e, window, spec_type=0):
        """
        Sets or updates the sideband windows for a specific peak.

        Parameters:
        - peak_energy: The energy of the peak (in keV).
        - delta_e: Energy scaling factor for the windows.
        - window: List of window intervals relative to delta_e.
        - spec_type: 0 for foreground spectrum, 1 for environmental background.
        """
        assert isinstance(delta_e, (int, float)), "delta_e must be a number."
        assert len(window) == 3 and all(len(w) == 2 for w in window), \
            "Window must be a list of three [start, end] intervals."

        key = f"{round(float(peak_energy), 4)}"  # normaslize for float issues

        # Create default sideband structure if key doesn't exist
        if key not in self.sideband_pars:
            self.sideband_pars[key] = [float(key), None, None, None]  # [energy, delta_e, fg_window, bg_window]

        self.sideband_pars[key][1] = delta_e
        if spec_type == 0:
            self.sideband_pars[key][2] = window
        elif spec_type == 1:
            self.sideband_pars[key][3] = window


    def find_peak_energies(self, low=609, high=2614):
        """
        Adjust the peak energies based on observed peaks in the spectrum.

        Parameters:
        - low: Lower reference peak energy (default 609 keV).
        - high: Higher reference peak energy (default 2614 keV).
        """
        masklow = (self.spec.bin_centers_kev > (low - 15)) & (self.spec.bin_centers_kev < (low + 15))
        maxbinlow = np.argmax(self.spec.counts_vals[masklow])
        maskhigh = (self.spec.bin_centers_kev > (high - 15)) & (self.spec.bin_centers_kev < (high + 15))
        maxbinhigh = np.argmax(self.spec.counts_vals[maskhigh])

        dElow = low - self.spec.bin_centers_kev[np.where(masklow)[0][0] + maxbinlow]
        dEhigh = high - self.spec.bin_centers_kev[np.where(maskhigh)[0][0] + maxbinhigh]

        E_scale = (dEhigh - dElow) / (high - low)
        E_shift = dEhigh - high * E_scale

        new_peak_energy = lambda E: float(E) - (E_shift + (E_scale * float(E)))
        for peak_energy in self.sideband_pars:
            adjusted_energy = new_peak_energy(peak_energy)
            self.sideband_pars[f'{peak_energy}'][0] = adjusted_energy
            print(f"{peak_energy} keV peak adjusted to {adjusted_energy:.2f} keV")

    def get_sideband_windows(self, key, spec_type=0):
        """
        Retrieves indices for sideband windows.

        Parameters:
        - key: Sideband parameters for a specific peak.
        - spec_type: 0 for foreground, 1 for environmental background.

        Returns:
        - index: List of indices for the sideband windows.
        """
        index = []
        if spec_type == 0:
            energy_array = self.bgsub.bin_centers_kev
        else:
            energy_array = self.env_bg.bin_centers_kev
        window = key[2] if spec_type == 0 else key[3]
        for i in range(3):
            low = key[0] + window[i][0] * key[1]
            high = key[0] + window[i][1] * key[1]
            mask = (energy_array > low) & (energy_array <= high)
            indices = np.where(mask)
            index.append(indices)
        return index

    def get_counts_and_bins(self, spectra, bins):
        """
        Calculates counts and bin ranges for given bins.

        Parameters:
        - spectra: Spectrum object.
        - bins: List of bin ranges.

        Returns:
        - counts: List of counts for each bin range.
        - bin_range: List of bin widths for each bin range.
        """
        counts = []
        bin_range = []
        for i in range(len(bins)):
            bin_indices = bins[i][0]
            if len(bin_indices) == 0:
                counts.append(0)
                bin_range.append(0)
                continue
            start = bin_indices[0]
            end = bin_indices[-1] + 1  # Include the last bin
            counts.append(np.sum(spectra.counts_vals[start:end]))
            bin_range.append(end - start)
        return counts, bin_range

    def get_counts(self, verbose=True):
        net_counts = []
        uncertainties = []

        for key in self.sideband_pars:
            pars = self.sideband_pars[key]
            bins_spec = self.get_sideband_windows(pars, spec_type=0)
            speccounts, spec_bin_range = self.get_counts_and_bins(self.spec, bins_spec)
            bins_bg = self.get_sideband_windows(pars, spec_type=1)
            bgcounts, bg_bin_range = self.get_counts_and_bins(self.env_bg, bins_bg)

            # Debugging output for bin ranges and counts
            if verbose:
                print(f"\nEnergy: {pars[0]} keV")
                print(f"Foreground sidebands: Counts={speccounts}, Bin ranges={spec_bin_range}")
                print(f"Background sidebands: Counts={bgcounts}, Bin ranges={bg_bin_range}")

            # Background estimation for sample spectrum
            if spec_bin_range[0] > 0 and spec_bin_range[2] > 0:
                backgroundspec = spec_bin_range[1] * (
                    speccounts[0] / spec_bin_range[0] + speccounts[2] / spec_bin_range[2]
                ) / 2
            else:
                backgroundspec = 0
                if verbose:
                    print(f"Warning: Empty or invalid sideband bins for foreground at {pars[0]} keV.")

            # Background estimation for environmental background
            if bg_bin_range[0] > 0 and bg_bin_range[2] > 0:
                backgroundbg = bg_bin_range[1] * (
                    bgcounts[0] / bg_bin_range[0] + bgcounts[2] / bg_bin_range[2]
                ) / 2
            else:
                backgroundbg = 0
                if verbose:
                    print(f"Warning: Empty or invalid sideband bins for background at {pars[0]} keV.")

            # Scale background counts to match sample spectrum's livetime
            bg_scale_factor = self.spec.livetime / self.env_bg.livetime
            scaled_bgcounts_peak = bgcounts[1] * bg_scale_factor
            scaled_backgroundbg = backgroundbg * bg_scale_factor

            # Debugging output for scaled background values
            if verbose:
                print(f"Scaled bg peak: {scaled_bgcounts_peak}, Scaled sideband bg: {scaled_backgroundbg}")
                print(f"Signal peak counts: {speccounts[1]}, Backgroundspec: {backgroundspec}")

            # Net counts calculation
            inet_counts = (speccounts[1] - backgroundspec) - (scaled_bgcounts_peak - scaled_backgroundbg)

            # Prevent negative counts
            if inet_counts < 0:
                if verbose:
                    print(f"Correcting inet_counts for {pars[0]} keV from {inet_counts} to 0.")
                inet_counts = 0

            net_counts.append(inet_counts)
            if verbose:
                print(f"Net counts at {pars[0]} keV: {inet_counts}")

            # Calculate uncertainties
            unccounts_spec = []
            for i in range(len(bins_spec)):
                bin_indices = bins_spec[i][0]
                if len(bin_indices) == 0:
                    unccounts_spec.append(0)
                    continue
                start = bin_indices[0]
                end = bin_indices[-1] + 1
                unccounts_spec.append(np.sum(self.spec.counts_vals[start:end]))

            unccounts_bg = []
            for i in range(len(bins_bg)):
                bin_indices = bins_bg[i][0]
                if len(bin_indices) == 0:
                    unccounts_bg.append(0)
                    continue
                start = bin_indices[0]
                end = bin_indices[-1] + 1
                unccounts_bg.append(np.sum(self.env_bg.counts_vals[start:end]) * bg_scale_factor)

            # Debugging output for uncertainties
            if verbose:
                print(f"Uncertainty components for {pars[0]} keV: Foreground={unccounts_spec}, Background={unccounts_bg}")

            s_target_gross = np.sqrt(unccounts_spec[1])
            s_sideband_spec = np.sqrt(unccounts_spec[0] + unccounts_spec[2]) / 2
            s_bg_gross = np.sqrt(unccounts_bg[1])
            s_sideband_bg = np.sqrt(unccounts_bg[0] + unccounts_bg[2]) / 2
            s = np.sqrt(s_target_gross**2 + s_sideband_spec**2 + s_bg_gross**2 + s_sideband_bg**2)
            uncertainties.append(s)

        return net_counts, uncertainties


    def f_near(self, a, a0):
        idx = np.abs(a - a0).argmin()
        return idx

    def plot_peak_region(self, spectrum, key=None, spec_type=0):
        """
        Plots the peak region with sidebands highlighted.

        Parameters:
        - spectrum: Spectrum object to plot.
        - key: Energy peak to plot.
        - spec_type: 0 for foreground, 1 for environmental background.
        """
        # normalize the key so it matches whatever was stored in set_sideband
        key = f"{round(float(key), 4)}"
        if key not in self.sideband_pars:
            # optional: try to find the closest key within a tolerance
            for k in self.sideband_pars:
                if abs(float(k) - float(key)) < 1e-3:
                    key = k
                    break
            else:
                raise KeyError(f"Plot Peak Region: {key} keV energy peak not found in sideband parameters")

        counts = spectrum.counts_vals
        energies = spectrum.bin_centers_kev
        idx = self.f_near(energies, float(key))
        roi_low = max(idx - 50, 0)
        roi_high = min(idx + 50, len(energies))

        plot_counts = counts[roi_low:roi_high]
        plot_energies = energies[roi_low:roi_high]

        bins = self.get_sideband_windows(self.sideband_pars[key], spec_type=spec_type)
        low_bins = bins[0][0]
        peak_bins = bins[1][0]
        high_bins = bins[2][0]

        low_counts = counts[low_bins]
        low_energies = energies[low_bins]

        peak_counts = counts[peak_bins]
        peak_energies = energies[peak_bins]

        high_counts = counts[high_bins]
        high_energies = energies[high_bins]

        fig, ax = plt.subplots()
        ax.plot(plot_energies, plot_counts)
        ax.fill_between(low_energies, 0, low_counts, facecolor='green', interpolate=True)
        ax.fill_between(high_energies, 0, high_counts, facecolor='red', interpolate=True)
        ax.fill_between(peak_energies, 0, peak_counts, facecolor='blue', interpolate=True)
        ax.set_yscale('log')
        plt.title(f"{key} keV Peak")


    def get_counts_for_energies(self, energies, verbose=True):
        """
        Returns the counts and uncertainties for specific energies.

        Parameters:
        - energies: List of energy values for which to calculate counts and uncertainties.
        - verbose: If True, prints additional information about the counts and background.

        Returns:
        - net_counts: List of net counts corresponding to the specific energies.
        - uncertainties: List of uncertainties corresponding to the specific energies.
        """
        net_counts = []
        uncertainties = []

        for energy in energies:
            key = f'{energy}'
            if key in self.sideband_pars:
                pars = self.sideband_pars[key]
                if self.sub_type == 1:
                    bins = self.get_sideband_windows(pars)
                    counts, bin_range = self.get_counts_and_bins(self.bgsub, bins)
                    if bin_range[0] > 0 and bin_range[2] > 0:
                        bg = bin_range[1] * (counts[0] / bin_range[0] + counts[2] / bin_range[2]) / 2
                    else:
                        bg = 0
                    net_count = counts[1] - bg
                    net_counts.append(net_count)
                    if verbose:
                        print(f"Peak counts at {pars[0]} keV: {counts[1]}")
                        print(f"Background counts at {pars[0]} keV: {bg}")

                    # Calculate uncertainties
                    unccounts_spec = []
                    for i in range(len(bins)):
                        bin_indices = bins[i][0]
                        if len(bin_indices) == 0:
                            unccounts_spec.append(0)
                            continue
                        start = bin_indices[0]
                        end = bin_indices[-1] + 1
                        unccounts_spec.append(np.sum(self.bgsub.counts_vals[start:end]))

                    s_target_gross = np.sqrt(unccounts_spec[1])
                    s_sideband_spec = np.sqrt(unccounts_spec[0] + unccounts_spec[2]) / 2
                    s = np.sqrt(s_target_gross ** 2 + s_sideband_spec ** 2)
                    uncertainties.append(s)

                else:
                    bins_spec = self.get_sideband_windows(pars, spec_type=0)
                    speccounts, spec_bin_range = self.get_counts_and_bins(self.spec, bins_spec)
                    bins_bg = self.get_sideband_windows(pars, spec_type=1)
                    bgcounts, bg_bin_range = self.get_counts_and_bins(self.env_bg, bins_bg)

                    if spec_bin_range[0] > 0 and spec_bin_range[2] > 0:
                        backgroundspec = spec_bin_range[1] * (
                            speccounts[0] / spec_bin_range[0] + speccounts[2] / spec_bin_range[2]
                        ) / 2
                    else:
                        backgroundspec = 0

                    if bg_bin_range[0] > 0 and bg_bin_range[2] > 0:
                        backgroundbg = bg_bin_range[1] * (
                            bgcounts[0] / bg_bin_range[0] + bgcounts[2] / bg_bin_range[2]
                        ) / 2
                    else:
                        backgroundbg = 0

                    bg_scale_factor = self.spec.livetime / self.env_bg.livetime
                    scaled_bgcounts_peak = bgcounts[1] * bg_scale_factor
                    scaled_backgroundbg = backgroundbg * bg_scale_factor

                    net_count = (speccounts[1] - backgroundspec) - (scaled_bgcounts_peak - scaled_backgroundbg)

                    if net_count < 0:
                        net_count = 0

                    net_counts.append(net_count)
                    if verbose:
                        print(f"Signal background at {pars[0]} keV: {backgroundspec}")
                        print(f"Signal peak counts at {pars[0]} keV: {speccounts[1]}")

                    # Calculate uncertainties
                    unccounts_spec = []
                    for i in range(len(bins_spec)):
                        bin_indices = bins_spec[i][0]
                        if len(bin_indices) == 0:
                            unccounts_spec.append(0)
                            continue
                        start = bin_indices[0]
                        end = bin_indices[-1] + 1
                        unccounts_spec.append(np.sum(self.spec.counts_vals[start:end]))

                    unccounts_bg = []
                    for i in range(len(bins_bg)):
                        bin_indices = bins_bg[i][0]
                        if len(bin_indices) == 0:
                            unccounts_bg.append(0)
                            continue
                        start = bin_indices[0]
                        end = bin_indices[-1] + 1
                        unccounts_bg.append(np.sum(self.env_bg.counts_vals[start:end]) * bg_scale_factor)

                    s_target_gross = np.sqrt(unccounts_spec[1])
                    s_sideband_spec = np.sqrt(unccounts_spec[0] + unccounts_spec[2]) / 2
                    s_bg_gross = np.sqrt(unccounts_bg[1])
                    s_sideband_bg = np.sqrt(unccounts_bg[0] + unccounts_bg[2]) / 2
                    s = np.sqrt(s_target_gross**2 + s_sideband_spec**2 + s_bg_gross**2 + s_sideband_bg**2)
                    uncertainties.append(s)
            else:
                net_counts.append(0)
                uncertainties.append(0)
                if verbose:
                    print(f"Energy {energy} not found in sideband parameters.")

        return net_counts, uncertainties
