from becquerel import Spectrum
import numpy as np
import matplotlib.pyplot as plt
import math as m


class ROI(object):
    def __init__(self, spec, bg, energy_peaks, sub_type, poly_degree=2):
        """
        Initialize class for interpolation method

        Parameters:
        - spec: Spectrum object (signal)
        - bg: Background spectrum
        - energy_peaks: List of target peaks
        - sub_type: Type of background subtraction to use (0 = no subtraction, 1 = polynomial fit subtraction)
        - poly_degree: Degree of the polynomial for background fitting (use 2)
        """
        self.spec = spec
        self.bg = bg
        self.sub_type = sub_type
        self.poly_degree = poly_degree
        ###
        ### The roi pars are hard coded in right now but we could change that
        self.roi_pars = {
            f"set{i + 1}": {
                "peaks": peaks_array,
                "window": 5,    
                "bounds": [-2, 2]
            }
            for i, peaks_array in enumerate(energy_peaks)  # energy_peaks is a list of arrays
        }
        print(f"ROI initialized with {len(self.roi_pars)} sets of target peaks.")

    def fit_polynomial_for_peak(self, peak, bounds, window_size=5):
        """
        Fit a polynomial under an individual peak using its specific background region.

        Parameters:
        - peak: Energy of the individual peak (float or int).
        - bounds: Integration bounds relative to the peak [lower_bound, upper_bound].
        - window_size: Size of the window around the peak for fitting the background polynomial.

        Returns:
        - poly_vals: The polynomial fit values within the peak's integration region.
        - peak_mask: Mask for the peak's integration region in the spectrum.
        - poly_func: The polynomial function fitted to the background.
        """
        lower_bound = peak + bounds[0]
        upper_bound = peak + bounds[1]

        # Define the background region for polynomial fitting
        mask = (self.bg.bin_centers_kev >= lower_bound - window_size) & \
               (self.bg.bin_centers_kev <= upper_bound + window_size)
        bg_x = self.bg.bin_centers_kev[mask]
        bg_y = self.bg.cps_vals[mask]

        # Fit a polynomial to the background data
        poly_coeffs = np.polyfit(bg_x, bg_y, self.poly_degree)
        self.poly_func = np.poly1d(poly_coeffs)

        # Evaluate the polynomial within the integration bounds for the peak
        peak_mask = (self.spec.bin_centers_kev >= lower_bound) & (self.spec.bin_centers_kev <= upper_bound)
        poly_vals = self.poly_func(self.spec.bin_centers_kev[peak_mask])

        return poly_vals, peak_mask, self.poly_func

    def get_counts(self, labels, verbose=True):
        """
        Get the net counts and uncertainties for each peak individually.

        Parameters:
        - labels: List of ROI labels (e.g., ["set1", "set2"]).
        - verbose: If True, prints debug information.

        Returns:
        - counts: List of net counts for each ROI.
        - uncertainties: List of uncertainties for each ROI.
        """
        counts = []
        uncertainties = []

        for label in labels:
            assert label in self.roi_pars, f"Count Calculation Error: {label} not found in ROI parameters."
            roi_info = self.roi_pars[label]

            energy_peaks = roi_info["peaks"]
            bounds = roi_info["bounds"]

            # Process each peak individually
            for peak in energy_peaks:
                # Fit polynomial and subtract background
                poly_vals, peak_mask, poly_func = self.fit_polynomial_for_peak(peak, bounds)
                #net_signal = np.sum(self.spec.cps_vals[peak_mask])
                #background_under_peak = np.sum(poly_vals)
                
                net_signal = np.sum(self.spec.cps_vals[peak_mask]) * self.spec.livetime
                background_under_peak = np.sum(poly_vals) * self.spec.livetime

                net_counts = net_signal - background_under_peak
                uncertainty = np.sqrt(net_signal)  # Poisson uncertainty

                if verbose:
                    print(f"Processed peak at {peak:.2f} keV:")
                    print(f" - Net counts: {net_counts}")
                    print(f" - Uncertainty: {uncertainty}")
                    print(f"- Polynomial function: {poly_func}")

                # Plot the spectrum, the peak region, and the polynomial fit

                '''
                plt.figure(figsize=(8, 6))
                plt.plot(self.spec.bin_centers_kev, self.spec.cps_vals, label="Signal Spectrum", color="blue")
                plt.plot(self.spec.bin_centers_kev[peak_mask], poly_vals, label="Fitted Polynomial", linestyle="--", color="orange")
                plt.axvline(peak + bounds[0], color="green", linestyle=":", label="Integration Start")
                plt.axvline(peak + bounds[1], color="red", linestyle=":", label="Integration End")
                plt.xlabel("Energy (keV)")
                plt.ylabel("Counts")
                plt.title(f"Polynomial Fit for Peak at {peak:.2f} keV")
                plt.legend()
                plt.grid(alpha=0.5)
                plt.show()

                '''
                # Plot the spectrum, the peak region, and the polynomial fit
                plt.figure(figsize=(8, 6))
                plt.plot(self.spec.bin_centers_kev, self.spec.cps_vals * self.spec.livetime, label="Signal Spectrum (scaled)", color="blue")
                plt.plot(self.spec.bin_centers_kev[peak_mask], poly_vals * self.spec.livetime, label="Fitted Polynomial (scaled)", linestyle="--", color="orange")
                plt.axvline(peak + bounds[0], color="green", linestyle=":", label="Integration Start")
                plt.axvline(peak + bounds[1], color="red", linestyle=":", label="Integration End")
                plt.xlim(peak + bounds[0] - 10, peak + bounds[1] + 10)
                # Add labels
                # plt.plot(self.fit_polynomial_for_peak(peak_mask,*poly_vals))
                plt.plot(self.bg.bin_centers_kev[peak_mask], self.poly_func(self.bg.bin_centers_kev[peak_mask]))
                plt.xlabel("Energy (keV)")
                plt.ylabel("Counts")

                # Add other plot details
                plt.title(f"Polynomial Fit for peak at {peak:.2f} keV")
                plt.legend()
                plt.grid(alpha=0.5)
                plt.yscale('log')
                plt.show()


                counts.append(net_counts)
                uncertainties.append(uncertainty)

        return counts, uncertainties


