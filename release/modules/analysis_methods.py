import becquerel as bq
from becquerel.tools.isotope import Isotope
from becquerel.tools.isotope_qty import IsotopeQuantity, NeutronIrradiation
from becquerel import Spectrum
import numpy as np
import math as m
import warnings
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objs as go
from bs4 import BeautifulSoup
import urllib.request
from uncertainties import unumpy
from uncertainties import ufloat, nominal_value, std_dev
import datetime
import PF
import SideBand
import interpolation_ROI
import re
import json
import logging
from NAA import naa_Isotopic_Abundance as nid
from NAA import naa_np_reactions as npr
from bs4 import BeautifulSoup  # Ensure BeautifulSoup is imported if used
import requests  # Assuming requests is used within urlcreator

def normal(x):
    return np.log(x / 1461)


class Efficiency(object):
    """
    Object for undertaking the Efficiency Calibration of a detector.
    Currently only plots the Efficiency versus Energy data and the fitted curve.

    Use cases:
        - apply polynomial fit to input energies
    """

    def __init__(self, source_energies=None, eff=None, eff_unc=None):
        """
        Initialize

        # Arguments:
        source_energies - the list of the energies associated to the given efficiencies in eff \n
        eff - the list of efficiencies associated to the given energies in source_energies \n
        eff_unc - the uncertainty in the efficiencies in eff

        """
        # type assumptions are made at various points - so we are explicitly fixing the type here
        self.z_cov = None
        if source_energies is None:
            source_energies = []
        if isinstance(source_energies, list):
            self.energy = source_energies
        else:
            self.energy = source_energies.tolist()
        if eff is not None:
            if isinstance(eff, list):
                self.values = eff
            else:
                self.values = eff.tolist()
        if eff_unc is not None:
            if isinstance(eff_unc, list):
                self.unc = eff_unc
            else:
                self.unc = eff_unc.tolist()

        self.space = np.linspace(1, 2947, 540)
        self.z = []
        self.fit = []
        self.fit_lower = []
        self.fit_upper = []

    def func3(self, x):
        """
        Returns an efficiency value at a given x using the coefficients of the fit from the Efficiency object.
        The x values are normalized to the K-40 peak (1461 keV)

        # Arguments:
        x - an energy value in keV
        """
        func_value = (self.z[0] * normal(x) ** 4) + \
                     (self.z[1] * normal(x) ** 3) + \
                     (self.z[2] * normal(x) ** 2) + \
                     (self.z[3] * normal(x)) + \
                     (self.z[4])
        return func_value

    def func3_error(self, x, side):
        """
        Returns the error of the fit function by producing a random distribution using the fit parameters.

        # Arguments:
        x - an energy value in keV \n
        side - determines whether the function returns the upper (0) or lower bound (1)
        """
        # generate sample of possible parameter values based on the covariance matrix from the fit
        sample_par = np.random.multivariate_normal(mean=self.z.reshape(len(self.z), ), cov=self.z_cov, size=1000)
        sample_z = np.transpose(sample_par)
        # We can now calculate the range of function values at a given x based on the sample of parameter values
        func_values = (sample_z[0] * normal(x) ** 4) + \
                      (sample_z[1] * normal(x) ** 3) + \
                      (sample_z[2] * normal(x) ** 2) + \
                      (sample_z[3] * normal(x)) + \
                      (sample_z[4])
        # 1-sigma upper and lower bounds on the function value given assuming a gaussian distribution
        if side == 0:
            return np.mean(func_values) + np.std(func_values)
        else:
            return np.mean(func_values) - np.std(func_values)

    def new_func(self, x):
        """
        Returns the value of func3 raised to the power of e

        # Arguments:
        x - an energy value in keV
        """
        return np.exp(self.func3(x))

    def new_func_upper(self, x):
        """
        Returns the upper bound value of func3_error raised to the power of e

        # Arguments:
        x - an energy value in keV
        """
        return np.exp(self.func3_error(x, 0))

    def new_func_lower(self, x):
        """
        Returns the lower bound value of func3_error raised to the power of e

        # Arguments:
        x - an energy value in keV
        """
        return np.exp(self.func3_error(x, 1))

    def new_func_error(self, x):
        """
        Returns the average error (using the lower and upper bound)

        # Arguments:
        x - an energy value in keV
        """
        error = np.abs(self.new_func_upper(x) - self.new_func_lower(x)) / 2.0
        return error

    def mutate(self):
        """
        Mutates data and creates the fit function.
        """
        if len(self.unc) > 0:
            if len(self.energy) != len(self.unc):
                print(
                    "Error: cannot perform fit without the same number of input energies, efficiencies, "
                    "and uncertainties!")
                return
            x = np.log(np.array(self.energy) / 1461)
            y = np.log(np.array(self.values))
            # log_err = .5*(np.log(self.values+self.unc)-np.log(self.values-self.unc))
            log_err = np.array(self.values) / np.array(self.unc)
            err_weight = 1 / log_err
        else:
            print("Error: cannot perform fit without input energies, efficiencies, and uncertainties!")
            return None
        return x, y, err_weight

    def fill_fit_func(self):
        """
        Fills the fit array from 1 to 2,947 keV, using 540 values.
        """
        for i in self.space:
            self.fit.append(self.new_func(i))
            self.fit_upper.append(self.new_func_upper(i))
            self.fit_lower.append(self.new_func_lower(i))
#2/17/2026 edit to fitting
    def fitting(self):
        """
        Fits the data.
        """
        # old version
        #x, y, _ = self.mutate()
        #self.z, self.z_cov = np.polyfit(x, y, 4, cov=True)

        #new version
        x, y, w = self.mutate()
        self.z, self.z_cov = np.polyfit(x, y, 4, w=1.0/w, cov=True)
        if x is None:
            return

        self.z, self.z_cov = np.polyfit(x, y, 4, cov=True)
        self.fill_fit_func()

    def get_eff(self, energy):
        """
        Returns efficiency for a given energy

        # Arguments:
        energy - an energy value in keV
        """
        return self.new_func(energy)

    def get_eff_error(self, energy):
        """
        Returns efficiency for a given energy

        # Arguments:
        energy - an energy value in keV
        """
        return self.new_func_error(energy)

    def save_fit(self, filename='eff_calibration_parameters.json'):
        """
        Saves the fit parameters to a file

        # Arguments:
        filename - the resultant file name of the fit parameters, defaults to eff_calibration_parameters.json
        """
        print("Saving efficiency curve to", filename)
        print("Saving fit parameters:", self.z)
        print("Saving fit covariance:\n", self.z_cov)
        par_dict = {
            "parameters": self.z.tolist(),
            "covariance": self.z_cov.tolist(),
            "energies": self.energy,
            "efficiencies": self.values,
            "uncertainties": self.unc
        }
        with open(filename, 'w') as file:
            json.dump(par_dict, file)

    def set_parameters(self, filename='eff_calibration_parameters.json'):
        """
        Grabs the fit parameters from a given file and sets them in the Efficiency object

        # Arguments:
        filename - the file name of the json file the efficiency fit parameters are
        located, defaults to eff_calibration_parameters.json
        """
        file = open(filename, 'r')

        data = json.load(file)
        self.z = np.array(data['parameters'])
        self.z_cov = np.array(data['covariance'])
        self.energy = data['energies']
        self.values = data['efficiencies']
        self.unc = data['uncertainties']
        print("Loaded fit parameters 0-4:", self.z)
        print("Loaded fit covariance:", self.z_cov)
        if len(self.z) != 5:
            print('ERROR: file does not contain the correct number of parameters (5)')
            return
        self.fill_fit_func()

    import plotly.graph_objects as go


    def plotter_pretty(self, ylim=None, save=False, title="Efficiency Curve"):
        """
        Plots a nice pretty plot of the efficiency and it's uncertainty as well as the fit.

        # Arguments:
        ylim - sets a y limit on the plot in case the uncertainty makes the plot unreadable \n
        save - boolean values that establishes if you want to save the plot as a png \n
        title - sets the title of the plot, defaults to "Efficiency Curve"
        """
        fig = go.Figure([
            go.Scatter(
                name='Measurements',
                x=self.energy,
                y=self.values,
                mode='markers',
                error_y=dict(
                    type='data',  # value of error bar given in data coordinates
                    array=self.unc,
                    visible=True)
            ),
            go.Scatter(
                name='Fitted Curve',
                x=self.space,
                y=self.fit,
                mode='lines',
                line=dict(color='rgb(31, 119, 180)'),
            ),
            go.Scatter(
                name='Upper Bound',
                x=self.space,
                y=self.fit_upper,
                mode='lines',
                marker=dict(color="#444"),
                line=dict(width=0),
                showlegend=False
            ),
            go.Scatter(
                name='Lower Bound',
                x=self.space,
                y=self.fit_lower,
                marker=dict(color="#444"),
                line=dict(width=0),
                mode='lines',
                fillcolor='rgba(68, 68, 68, 0.3)',
                fill='tonexty',
                showlegend=False
            )
        ])
        fig.update_layout(
            xaxis_title='Energy [keV]',
            yaxis_title="Efficiency",
            title=title,
            hovermode="x"
        )
        plot_color = 'plotly_white'
        text_color = 'black'
        if ylim:
            fig.update_yaxes(range=[-0.002, ylim])
        fig.update_layout(plot_bgcolor='rgba(0,0,0,0)',
                          template=plot_color)
        fig.update_yaxes(showgrid=True,
                         gridcolor='gray',
                         linecolor=text_color,
                         tickcolor=text_color,
                         )
        fig.update_xaxes(gridcolor='gray',
                         linecolor=text_color,
                         tickcolor=text_color,
                         )
        if save:
            fig.write_image(f"{title.replace(' ','_')}.png")
        fig.show()


    def plotter(self, ylim=None, save=False, title='Efficiency Curve'):
        """
        Plots the data and the fit.

        # Arguments:
        ylim - sets a y limit on the plot in case the uncertainty makes the plot unreadable \n
        save - boolean values that establishes if you want to save the plot as a png \n
        title - sets the title of the plot, defaults to "Efficiency Curve"
        """
        plt.title('Efficiency Curve')
        plt.xlabel('Energy (keV)')
        plt.ylabel('Efficiency')
        plt.errorbar(self.energy, self.values, yerr=self.unc, fmt='ro', elinewidth=2, capsize=4)
        plt.plot(self.energy, self.values, 'ro')
        plt.grid()
        plt.plot(self.space, self.fit)
        plt.plot(self.space, self.fit_upper, '--')
        plt.plot(self.space, self.fit_lower, '--')
        plt.legend(('Data Points', 'Fitted Curve'), loc='upper right')
        if ylim is not None:
            plt.ylim(0, ylim)
        if save:
            title.replace(' ', '_')
            plt.savefig(f'{title}.png', dpi=200)
        plt.show()

    # input spectra and energy calibration


def urlcreator(abb, A_0):
    """
    Creates a URL for a given isotope

    # Arguments:
    abb - The elemental symbol for a given element, such as Na for sodium or Cs for cesium \n
    A_0 - The mass number of a given element, such as 137 for Cs-137
    """
    A_num = str(A_0)
    if len(A_num) == 1:
        A_num = '00' + A_num
    elif len(A_num) == 2:
        A_num = '0' + A_num
    else:
        A_num = A_num
    url = 'http://wwwndc.jaea.go.jp/cgi-bin/Tab80WWW.cgi?/data' \
          + '/JENDL/JENDL-5-prc/intern/' + abb.capitalize() + A_num + '.intern'
    try:
        import warnings as _w
        html = urllib.request.urlopen(url)
        with _w.catch_warnings():
            _w.filterwarnings("ignore", message=".*strip_cdata.*", category=DeprecationWarning)
            bslink = BeautifulSoup(html, 'lxml')
    except Exception as e:
        print(e)
        print(f"Could not retrieve cross section data for isotope: {abb.capitalize() + A_num}. Will be removed from dataframe")
        bslink = None

    return bslink


def efficiency(roi_result, source_activities, branching_ratio, roi_uncer, activities_uncer, livetime):
    """
    Returns the efficiency and uncertainty of the efficiency

    # Arguments:
    roi_result - list of counts inside the roi's of the spectra \n
    source_activities - the activities of the sources used to activate at the time of measurement \n
    branching_ratio - the branching ratios of the energies of the gamma rays \n
    roi_uncer - list of uncertainties that correspond to the counts in roi_result \n
    activities_uncer - the uncertainties of the activities \n
    livetime - the live time of the gamma ray spectra \n
    """
    eff = []
    eff_uncer = []
    for count, A, br, sigma_c, sigma_A in zip(roi_result, source_activities, branching_ratio, roi_uncer,
                                              activities_uncer):
        eff.append(count / livetime / A / br)
        eff_uncer.append(m.sqrt((sigma_c / A) ** 2 + (count * sigma_A / A ** 2) ** 2) / br / livetime)
    return eff, eff_uncer



# Configure logging
logging.basicConfig(
    filename='xsec_data_debug.log',
    level=logging.DEBUG,
    format='%(asctime)s:%(levelname)s:%(message)s'
)


def xsec_data(abb, A_0, reaction = '(n,γ)', energy = 'thermal'):
    """
    Extracts data from the iaea website

    # Arguments:
    abb - The elemental symbol for a given element, such as Na for sodium or Cs for cesium \n
    A_0 - The mass number of a given element, such as 137 for Cs-137
    """
    bslink = urlcreator(abb, A_0)
    if bslink is None: return None
    table = bslink.table
    table_rows = table.find_all('tr')
    for tr in table_rows:
        td = tr.find_all('td')
        row = [i.text for i in td]
        if len(row) > 0:
            if row[1].replace(' ', '') == reaction:
                match energy:
                    case 'thermal':
                        x_sec = row[2]
                    case 'maxwellian_average':
                        x_sec = row[3]
                    case 'g_factor':
                        x_sec = row[4]
                        continue
                    case 'resonance_integral':
                        x_sec = row[5]
                    case 'fast':
                        x_sec = row[-2]
                    case 'fiss_spec_avg':
                        x_sec = row[7]
                x_sec_s = x_sec.split(' ')
                x_val = float(x_sec_s[0])
                barn = x_sec_s[1]
                match barn:
                    case '(kb)':
                        x_val = 1e3 * x_val
                        return x_val
                    case '(mb)':
                        x_val = 1e-3 * x_val
                        return x_val
                    case '(μb)':
                        x_val = 1e-6 * x_val
                        return x_val
                    case '(nb)':
                        x_val = 1e-9 * x_val
                        return x_val
                    case _:
                        x_val = x_val
                        return x_val
    return None



def get_initial_isotopes(isotopes):
    """
    Returns the list of original isotopes that were irradiated

    # Arguments:
    isotopes - list of radioactive isotopes

    """
    init_isotopes = []
    for iso in isotopes:
        iso_name = re.findall("[a-zA-Z]+", iso)[0]
        if len(iso_name) > 1:
            iso_name = iso_name[0] + iso_name[1].lower()
        iso_A = int(re.findall("[0-9]+", iso)[0])
        iso_A0 = iso_A - 1
        np_parent = npr.np_reaction(iso_name + str(iso_A))
        n_gamma_parent = iso_name + str(iso_A0)
        if np_parent != None and n_gamma_parent.upper() not in nid.natural_isotope_dict:
            init_isotopes.append(np_parent.capitalize())
        else:
            init_isotopes.append(n_gamma_parent)
    return init_isotopes


def calculate_concentration(dataframes, name_in, name_out, flux, irr_start, irr_stop, specs, fast_flux = None):
    """
    Returns the concentration of each isotope

    # Arguments:
    dataframes - the pandas dataframes containing the list of isotopes and their activities \n
    name_in - the column name in the dataframe that represents the activities of the isotopes \n
    name_out - the column name that the concentrations will have \n
    flux - the flux of the source that was used to irradiate the sample \n
    irr_start - datetime object of when the irradiation was started \n
    irr_stop - datetime object of when the irradiation was stopped \n
    specs - the list of becquerel spectra objects
    """
    if fast_flux is None: fast_flux = flux
    initial = None
    x_val = None
    dropped_istopes = []
    is_fast = False
    for ispec, df in enumerate(dataframes):
        concentrations = []
        for i in range(len(df['isotopes'])):
            iso_name = re.findall("[a-zA-Z]+", df['isotopes'].iloc[i])[0].capitalize()
            iso_A = int(re.findall("[0-9]+", df['isotopes'].iloc[i])[0])
            iso_A0 = iso_A - 1
            np_parent = npr.np_reaction(iso_name + str(iso_A)) # Gets the parent for the (n,p) reaction
            try:
                # Checking if it is a (n,gamma) or (n,p) reaction
                if np_parent != None:
                    if iso_name.upper() + str(iso_A0) not in nid.natural_isotope_dict:
                        p_iso_name = np_parent[0:2]
                        x_val = xsec_data(p_iso_name, iso_A, '(n,p)', 'fast')
                        initial = Isotope(np_parent)
                        is_fast = True
                    else:
                        x_val = xsec_data(iso_name, iso_A0)
                        initial = Isotope(iso_name + str(iso_A0))
                else:
                    x_val = xsec_data(iso_name, iso_A0)
                    initial = Isotope(iso_name + str(iso_A0))

                # Sometimes we cannot we retrieve the cross section
                if x_val is None:
                    dropped_istopes.append(i)
                    continue
                # Mass calculation
                nuclide = Isotope(df['isotopes'].iloc[i])
                isotope = IsotopeQuantity(nuclide, date=specs[ispec].start_time, bq=df[name_in].iloc[i])
                if is_fast:
                    ni = NeutronIrradiation(irr_start, irr_stop, n_cm2_s=fast_flux)
                else:
                    ni = NeutronIrradiation(irr_start, irr_stop, n_cm2_s=flux)
                init_comp = ni.activate(x_val, initial=initial, activated=isotope)
                mass = init_comp.isotope.atomic_mass * init_comp.atoms_at(irr_stop) / 6.022e23
                concentrations.append(mass)
            except Exception as e:  # edited
                print('Error')
                print(e)
                print(initial.is_stable, initial.half_life)
                print(df['isotopes'].iloc[i], iso_A0)
                concentrations.append(0)
                pass
        if dropped_istopes != []: # Drops any isotope whose cross section we could not retrieve
            df = df.drop(dropped_istopes)
            df = df.reset_index(drop=True)
            dropped_istopes = []
            is_fast = False
        df[name_out] = concentrations
    return dataframes


from datetime import datetime
from pyteomics.mass import nist_mass

def calculate_concentration_v4(
    df,
    name_in="AvgActivity",
    name_out="Concentration",
    flux=None,
    irr_start=None,
    irr_stop=None,
    spectra_dict=None,        # spectrum objects with .start_time / .stop_time
    sample_mass=1.0,          # g
    fast_flux=None,
    verbose=True,
    drop_if_fully_decayed=True,
    decay_drop_halflives=12   # drop if t_decay > N * t_half (default ~12 hl -> ~1/4096)
):
    """
    Elemental concentration from measured product activity (at counting time).

    Uses:
      A_meas = N_target * (σ * Φ * (1 - exp(-λ * t_irr))) * exp(-λ * t_decay)

    Solve for N_target, then:
      mass_element = (N_target * atomic_mass_g) / IA
      concentration = mass_element / sample_mass

    Notes:
      - atomic_mass_g from nist_mass is grams-per-atom (i.e., molar_mass / N_A)
      - IA must be in fractional units (0..1) for the capturing parent isotope
      - For fast reactions ((n,p), (n,α), (n,2n), etc.) we force XSfast + fast_flux.
      - For (n,γ) we prefer XSth + thermal flux, falling back to XSfast if needed.
    """

    def _to_float(x):
        if isinstance(x, (int, float, np.floating)):
            return float(x)
        if x is None:
            return np.nan
        s = str(x).strip()
        if s == "" or s.lower() == "nan":
            return np.nan
        m = re.findall(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", s)
        return float(m[0]) if m else np.nan

    BARN_TO_CM2 = 1e-24
    results = []
    dropped = []

    # sanity on inputs
    if flux is None:
        raise ValueError("Flux must be provided.")
    if irr_start is None or irr_stop is None:
        raise ValueError("irr_start and irr_stop are required.")
    if spectra_dict is None:
        raise ValueError("spectra_dict is required for spectrum timing.")

    # ensure datetimes
    if isinstance(irr_start, str):
        irr_start = datetime.fromisoformat(irr_start)
    if isinstance(irr_stop, str):
        irr_stop = datetime.fromisoformat(irr_stop)

    delta_t_irr = (irr_stop - irr_start).total_seconds()

    for idx, row in df.iterrows():
        try:
            # spectrum timing
            spec_name = str(row.get("Spectrum", "")).strip()
            if not spec_name or spec_name not in spectra_dict:
                raise ValueError("Missing/invalid Spectrum reference.")

            spec = spectra_dict[spec_name]
            meas_start = getattr(spec, "start_time", None)
            meas_stop  = getattr(spec, "stop_time", None)
            if isinstance(meas_start, str):
                meas_start = datetime.fromisoformat(meas_start)
            if isinstance(meas_stop, str):
                meas_stop = datetime.fromisoformat(meas_stop)
            if not (meas_start and meas_stop):
                raise ValueError(f"Spectrum {spec_name} missing start/stop time.")

            t_meas_mid = meas_start + 0.5 * (meas_stop - meas_start)
            t_decay = (t_meas_mid - irr_stop).total_seconds()
            if not np.isfinite(t_decay):
                raise ValueError("Invalid decay time.")

            iso_name    = str(row.get("Isotope", "")).strip()
            parent_name = str(row.get("ParentIsotope", "")).strip()

            # activity at counting
            A = row.get(name_in, np.nan)
            if hasattr(A, "n"):  # uncertainties.UFloat
                A = float(A.n)
            elif isinstance(A, (list, tuple, np.ndarray)):
                A = float(A[0]) if len(A) else np.nan
            A = _to_float(A)
            if not np.isfinite(A) or A <= 0:
                results.append(np.nan)
                dropped.append({"Isotope": iso_name, "Reason": "invalid activity"})
                continue

            # half-life and lambda
            t_half = _to_float(row.get("HalfLife", np.nan))
            if not np.isfinite(t_half) or t_half <= 0:
                results.append(np.nan)
                dropped.append({"Isotope": iso_name,
                                "Reason": f"invalid half-life ({row.get('HalfLife')})"})
                continue
            lam = np.log(2.0) / t_half

            # optional: drop if hopelessly decayed relative to delay
            if drop_if_fully_decayed and t_decay > decay_drop_halflives * t_half:
                results.append(np.nan)
                dropped.append({
                    "Isotope": iso_name,
                    "Reason": f"decayed away (t_decay={t_decay:.1f}s >> t_half={t_half:.1f}s)"
                })
                if verbose:
                    print(f"[{idx}] {iso_name} ({spec_name}) — dropped: decayed away "
                          f"({t_decay/t_half:.1f} half-lives)")
                continue

            # -------------------------------------------------------
            #  PHYSICALLY CORRECT CROSS-SECTION / FLUX SELECTION
            # -------------------------------------------------------
            rxn = str(row.get("RXN_TYPE", "")).lower().replace(" ", "")

            xs_th = _to_float(row.get("XSth", np.nan))
            xs_fa = _to_float(row.get("XSfast", np.nan))

            use_fast = False

            # --------------- FAST NEUTRON REACTIONS ----------------
            if any(k in rxn for k in ["n,p", "np", "(n,p)", "n,a", "n,α", "n,2n", "n,t"]):
                if np.isfinite(xs_fa):
                    xs = xs_fa
                    flux_use = fast_flux if fast_flux is not None else flux
                    use_fast = True
                else:
                    results.append(np.nan)
                    dropped.append({"Isotope": iso_name,
                                    "Reason": f"fast reaction {rxn} but no XSfast available"})
                    continue

            # --------------- THERMAL CAPTURE (n,γ) ------------------
            elif "n,g" in rxn or "ng" in rxn or rxn.strip() in ["n,gamma", "gamma"]:
                if np.isfinite(xs_th):
                    xs = xs_th
                    flux_use = flux
                elif np.isfinite(xs_fa):
                    xs = xs_fa
                    flux_use = fast_flux if fast_flux is not None else flux
                    use_fast = True
                else:
                    results.append(np.nan)
                    dropped.append({"Isotope": iso_name,
                                    "Reason": "no XSth or XSfast for (n,γ)"})
                    continue

            # --------------- UNKNOWN → choose best available --------
            else:
                if np.isfinite(xs_th):
                    xs = xs_th
                    flux_use = flux
                elif np.isfinite(xs_fa):
                    xs = xs_fa
                    flux_use = fast_flux if fast_flux is not None else flux
                    use_fast = True
                else:
                    results.append(np.nan)
                    dropped.append({"Isotope": iso_name,
                                    "Reason": f"unknown RXN_TYPE={rxn} and no usable XS"})
                    continue

            xs_cm2 = xs * BARN_TO_CM2

            # isotopic abundance for the capturing parent
            IA = _to_float(row.get("ParentAbun", np.nan))
            if np.isfinite(IA) and IA > 1.0:
                IA /= 100.0
            if not np.isfinite(IA) or IA <= 0:
                results.append(np.nan)
                dropped.append({"Isotope": iso_name,
                                "Reason": f"invalid ParentAbun ({row.get('ParentAbun')})"})
                continue

            # -----------------------------------------------------------
            # Robust Parent Isotope Parser
            # Accepts: Ni58, NI58, Ni-58, NI-58, ni 58, 58Ni, 58-Ni, etc.
            # -----------------------------------------------------------
            base_raw = parent_name if parent_name else iso_name
            clean = str(base_raw).replace(" ", "").replace("_", "")

            # Try standard: Ni58, Ni-58, NI58, etc.
            m = re.match(r"([A-Za-z]+)-?(\d+)$", clean)
            if not m:
                # Try reversed: 58Ni, 58-Ni
                m = re.match(r"(\d+)-?([A-Za-z]+)$", clean)
                if not m:
                    results.append(np.nan)
                    dropped.append({
                        "Isotope": iso_name,
                        "Reason": f'bad parent parse ("{parent_name}")'
                    })
                    continue
                else:
                    mass_str, elem_raw = m.groups()
            else:
                elem_raw, mass_str = m.groups()

            # canonical element symbol: first letter upper, rest lower
            elem = elem_raw[0].upper() + elem_raw[1:].lower()
            mass = int(mass_str)

            # atomic mass lookup from nist_mass
            try:
                # Keys are like "Ni-58", "Co-60", etc.
                atomic_mass_u = nist_mass[f"{elem}-{mass}"]  # g/mol
            except KeyError:
                # Some elements stored differently; try isotopic dict
                atomic_mass_u = nist_mass[elem][mass][0]

            # grams per atom (i.e., molar mass / N_A)
            atomic_mass_g = float(atomic_mass_u) * 1.66054e-24

            # activation build-up during irradiation
            sat = 1.0 - np.exp(-lam * delta_t_irr)

            # decay factor between EOI and counting (this is in the denominator!)
            decay_factor = np.exp(-lam * t_decay)

            denom = flux_use * xs_cm2 * sat * decay_factor
            if not np.isfinite(denom) or denom <= 0:
                results.append(np.nan)
                dropped.append({"Isotope": iso_name,
                                "Reason": "invalid flux/xs/sat/decay term"})
                continue

            # solve for number of parent target atoms present during irradiation
            N_target = A / denom  # atoms of the capturing isotope

            # element mass fraction
            conc = (N_target * atomic_mass_g) / (IA * sample_mass)

            if verbose:
                parent_label = parent_name if parent_name else f"{elem}-{mass}"
                print(f"[{idx}] {iso_name} via {parent_label} ({spec_name})")
                print(f"  A={A:.3e} Bq  t½={t_half:.3e}s  λ={lam:.3e}")
                print(f"  XS={xs:.3f} b  Flux={flux_use:.3e} n/cm²/s  ({'fast' if use_fast else 'thermal'})")
                print(f"  IA={IA:.6g}  ΔT_irr={delta_t_irr:.1f}s  Decay={t_decay:.1f}s")
                print(f"  sat={sat:.3e}  decay_factor={decay_factor:.3e}")
                print(f"  N_target={N_target:.3e} atoms")
                print(f"→ Parent {parent_label} concentration = {conc:.3e} (fractional mass)\n")

            results.append(conc)

        except Exception as e:
            results.append(np.nan)
            dropped.append({"Isotope": row.get("Isotope", ""), "Reason": str(e)})

    df_out = df.copy()
    df_out[name_out] = results
    dropped_df = pd.DataFrame(dropped)
    return df_out, dropped_df



def propagate_concentration_uncertainty_v4(
    df,
    activity_col='AvgActivity',
    activity_unc_col='AvgActivityUncertainty',
    conc_col='Concentration',
    flux_col='Flux',
    flux_unc_col='FluxUnc',
    xs_col='XSth',
    xs_unc_col='XSth_unc',
    IA_col='NatAbundance',
    IA_unc_col='NatAbundance_unc',
    sample_mass=1.0,
    sample_mass_unc=0.005,
    out_col='ConcentrationUnc',
    ppm_col='ppm',
    ppm_unc_col='ppm_unc'
):
    """
    Propagate uncertainties for NAA concentration results.

    Includes contributions from:
        - Activity (counting statistics)
        - Sample mass
        - Neutron flux
        - Cross section
        - Isotopic abundance (if available)
    """

    # protect against divide-by-zero or missing columns
    rel_activity_unc = np.where(
        (df[activity_col] > 0) & np.isfinite(df[activity_col]),
        df[activity_unc_col] / df[activity_col],
        0
    )

    rel_sample_unc = sample_mass_unc / sample_mass

    rel_flux_unc = (
        df[flux_unc_col] / df[flux_col]
        if flux_col in df.columns and flux_unc_col in df.columns
        else 0
    )

    rel_xs_unc = (
        df[xs_unc_col] / df[xs_col]
        if xs_col in df.columns and xs_unc_col in df.columns
        else 0
    )

    rel_IA_unc = (
        df[IA_unc_col] / df[IA_col]
        if IA_col in df.columns and IA_unc_col in df.columns
        else 0
    )

    # total relative uncertainty
    rel_total_unc = np.sqrt(
        rel_activity_unc**2 +
        rel_sample_unc**2 +
        rel_flux_unc**2 +
        rel_xs_unc**2 +
        rel_IA_unc**2
    )

    # propagate to concentration
    df[out_col] = df[conc_col] * rel_total_unc

    # optionally propagate to ppm if present
    if ppm_col in df.columns:
        df[ppm_unc_col] = df[ppm_col] * rel_total_unc

    return df



"""

def propagate_concentration_uncertainty(
    df,
    activity_col='AvgActivity',
    activity_unc_col='AvgActivityUncertainty',
    conc_col='Concentration',
    sample_mass=1.0,
    sample_mass_unc=0.1,
    out_col='ConcentrationUnc',
    ppm_col='ppm',
    ppm_unc_col='ppm-unc'
):
    # '''
    Add propagated concentration and ppm uncertainties to a DataFrame.
    Assumes columns for activity and its uncertainty exist.
    # ''' add the quotes back later
    # Relative uncertainties
    rel_activity_unc = df[activity_unc_col] / df[activity_col]
    rel_samplemass_unc = sample_mass_unc / sample_mass

    # Total relative uncertainty on concentration (ignoring decay data & atomic mass error)
    rel_total_unc = np.sqrt(rel_activity_unc**2 + rel_samplemass_unc**2)
    df[out_col] = df[conc_col] * rel_total_unc

    # If ppm column exists, propagate its uncertainty
    if ppm_col in df.columns:
        rel_ppm_unc = np.sqrt(
            (df[out_col] / df[conc_col])**2 +
            (sample_mass_unc / sample_mass)**2
        )
        df[ppm_unc_col] = df[ppm_col] * rel_ppm_unc

    return df

"""


def apply_ecal(spec, e_cal):
    """
    Returns a spectra after being calibrated with a linear calibrated fit

    # Arguments:
    spec - the becquerel spectra object being calibrated \n
    e_cal - the calibration parameters being used to calibrate the object
    """
    e_cal_energies = e_cal[:, 0]
    e_cal_channels = e_cal[:, 1]
    cal = bq.LinearEnergyCal.from_points(e_cal_channels, e_cal_energies)
    spec.apply_calibration(cal)
    return spec



def get_energies(sample_spec, snr= 5, verbose=True):
    """
    Returns the peak energies using becquerel's peak finder on the background-subtracted data.

    Parameters:
        sample_spec (Spectrum): The background-subtracted Spectrum object being analyzed.
        verbose (bool): If True, prints detailed debug information.

    Returns:
        np.array: Array of detected peak energies.
    """
    # Proceed with peak finding on the counts data
    kernel = bq.GaussianPeakFilter(662, 3, fwhm_at_0=0.2)
    finder = bq.PeakFinder(sample_spec, kernel)

    # Optional plotting for debugging - replicate original plots

    # Plot the background-subtracted counts spectrum and components
    plt.figure(figsize=(10, 6))
    plt.plot(
        sample_spec.bin_centers_kev,
        sample_spec.counts_vals.clip(1e-1),
        label='Background-subtracted Counts'
    )
    plt.plot(
        sample_spec.bin_centers_kev,
        finder._peak_plus_bkg.clip(1e-1),
        label='Peaks + Continuum'
    )
    plt.plot(
        sample_spec.bin_centers_kev,
        finder._bkg.clip(1e-1),
        label='Continuum'
    )
    plt.plot(
        sample_spec.bin_centers_kev,
        finder._signal.clip(1e-1),
        label='Peaks'
    )
    plt.yscale('log')
    plt.xlim(sample_spec.bin_edges_kev[0], sample_spec.bin_edges_kev[-1])
    plt.xlabel('Energy (keV)')
    plt.ylabel('Counts')
    plt.legend()
    plt.tight_layout()
    plt.title('Background-subtracted Spectrum and Peak Finding Components')
    plt.show()

    # Reset and find peaks
    finder.reset()
    finder.find_peaks(min_snr= snr, xmin=sample_spec.bin_edges_kev[0])

    # Plot the detected peaks
    plt.figure(figsize=(10, 6))
    plt.title('Detected Peaks on Background-subtracted Spectrum (Counts)')
    finder.plot()
    plt.tight_layout()
    plt.show()

    energies = np.take(sample_spec.bin_centers_kev, finder.centroids)
    energies = np.round(energies, 2)

    if verbose:
        print(f"Detected Peak Energies: {energies}")

    return energies


def compare_peaks(raw, sub, tolerance=0.5):
    matches = []
    raw_only = []
    sub_only = []

    for energy_raw in raw:
        found = False
        for energy_sub in sub:
            if abs(energy_raw - energy_sub) <= tolerance:
                matches.append((energy_raw, energy_sub))
                found = True
                break
        if not found:
            raw_only.append(energy_raw)

    for energy_sub in sub:
        if not any(abs(energy_raw - energy_sub) <= tolerance for energy_raw in raw):
            sub_only.append(energy_sub)

    return matches, raw_only, sub_only

# Deprecated
def get_counts(roi_counting_object, energies = None, verbose = True):  # input energies
    """
    Returns the peak counts and uncertainties associated with those counts

    # Arguments:

    """
    # Peak Finder Method
    if isinstance(roi_counting_object, PF.PF):
        peak_counts = roi_counting_object.get_counts()
        return peak_counts
    # Sideband Method
    elif isinstance(roi_counting_object, SideBand.ROI):
        try:
            peak_counts, _ = roi_counting_object.get_counts_for_energies(energies, verbose)
            return peak_counts
        except Exception as e:
            print(e)
            print("Please provide a list of energies.")
    # Interpolation Method
    elif isinstance(roi_counting_object, list):
        peak_counts, uncertainties = 0, 0
        return peak_counts, uncertainties

    else:
        print('The only available method options are "peakfinder", "sideband", and "interpolation".')


def matrix(counts_list, energies_list):
    """
    Returns a merged and ordered dataframe of a given energies and their counts

    # Arguments:
    counts_list - list of counts corresponding to a given energy \n
    energies_list - list of energies that correspond to a given count
    """
    m1 = {'energies': energies_list[1], 'counts': counts_list[1]}
    m2 = {'energies': energies_list[2], 'counts': counts_list[2]}
    m3 = {'energies': energies_list[3], 'counts': counts_list[3]}

    df1 = pd.DataFrame(m1)
    df2 = pd.DataFrame(m2)
    df3 = pd.DataFrame(m3)

    ordered_set = pd.merge_ordered(df1, df2, df3)
    return ordered_set


def iso_activity(peak_counts, br, epsilon):
    """
    Returns the activity of an isotope

    # Arguments:
    peak_counts - the number of counts in the peak \n
    br - the branching ratio of the gamma ray energy at the peak \n
    epsilon - the absolute efficiency at the gamma ray energy
    """
    A = (peak_counts / (epsilon * br))
    return A


def get_dt(spectrum, t0):
    """
    Returns the time difference between a spectra's start time and a given time

    # Arguments:
    spectrum - becquerel spectra object
    t0 - a datetime object
    """
    dt = spectrum.start_time.timestamp() - t0
    return dt


def element_weight(Activity, M_A, iso_abundance, hl, flux, xs, Tirrad, dt):
    """
    Returns the element weight of an isotope

    # Arguments:
    Activity - the activity of the isotope \n
    M_A - the molar mass of the isotope \n
    iso_abundance - the isotopic abundance of the isotope \n
    hl - the half life of the isotope \n
    flux - the flux of the source used to irradiate the isotope (cm^-2 s^-1) \n
    xs - the neutron absorption cross-section of the isotope (cm^2) \n
    Tirrad - the amount of time the sample was irradiated for (s) \n
    dt - the amount of time since irradiation stop and when the spectra was taken
    """
    ew = (Activity * (M_A / (6.022 * 10 ** 23)) * (hl / m.log(2)) * (
            m.exp((dt * m.log(2)) / hl) / (flux * xs * Tirrad))) / iso_abundance
    return ew

def add_isotope(df, isotope, energies, branching_ratios):
    """
    Adds a row to the dataframe and then returns the new dataframe. Meant to be used after
    naa_isotope_analyzer.py

    # Arguments:
    df - dataframe of isotopes \n
    isotope - the isotope that is being added in the form of ABBR + A, such as CS137 or FE58 \n
    energies - the energies of the gamma rays the isotope emits
    branching_ratios - the branching ratios of the gamma ray energies
    """
    new_row = {'isotopes': isotope, 'energies': energies, 'branching_ratios': branching_ratios}
    return df._append(new_row, ignore_index=True)


def subtract_background(sample_spec: Spectrum, background_spec: Spectrum) -> Spectrum:
    """
    Subtracts the background spectrum from the sample spectrum,
    scaling the background counts to match the sample's livetime,
    and propagates uncertainties.

    Arguments:
        sample_spec (Spectrum): The sample Spectrum object with counts and livetime.
        background_spec (Spectrum): The background Spectrum object with counts and livetime.

    Returns:
        Spectrum: A new Spectrum object with background-subtracted counts and uncertainties.
    """

    # Type checking
    if not isinstance(sample_spec, Spectrum) or not isinstance(background_spec, Spectrum):
        raise TypeError("Both sample_spec and background_spec must be instances of Spectrum.")
        #I think in the future, we can expand this to work with spectral data
        #that is in the form of .csv with livetimes provided.

    # Ensure both spectra are calibrated
    if not sample_spec.is_calibrated or not background_spec.is_calibrated:
        raise ValueError("Both spectra must be calibrated before subtraction.")
        #another becquerel Spectrum object/class property.
        #Can do spec1.calibrate_like(spec2) if one is calibrated

    # Ensure bin edges match
    if not np.array_equal(sample_spec.bin_edges_kev, background_spec.bin_edges_kev):
        raise ValueError("Sample and background spectra must have identical bin edges for subtraction.")

    # Ensure both spectra have livetimes
    if sample_spec.livetime is None or background_spec.livetime is None:
        raise ValueError("Both sample and background spectra must have livetimes.")

    # Ensure livetimes are positive
    if sample_spec.livetime <= 0 or background_spec.livetime <= 0:
        raise ValueError("Livetime must be positive and non-zero.")

    # Scale the background counts to match the sample's livetime
    scale_factor = sample_spec.livetime / background_spec.livetime
    scaled_background_counts = background_spec.counts_vals * scale_factor
    scaled_background_uncs = background_spec.counts_uncs * scale_factor

    # Subtract scaled background counts from sample counts
    net_counts_vals = sample_spec.counts_vals - scaled_background_counts
    net_counts_uncs = np.sqrt(sample_spec.counts_uncs**2 + scaled_background_uncs**2)

    # Handle negative counts by setting them to zero and issuing a warning
    negative_mask = net_counts_vals < 0
    if np.any(negative_mask):
        warnings.warn(
            "Some bins have negative counts after background subtraction. These bins are set to zero.",
            UserWarning
        )
        net_counts_vals[negative_mask] = 0
        net_counts_uncs[negative_mask] = 0

    # Create a new Spectrum object with adjusted counts and uncertainties
    net_spectrum = Spectrum(
        counts=net_counts_vals,
        uncs=net_counts_uncs,
        bin_edges_kev=sample_spec.bin_edges_kev,
        livetime=sample_spec.livetime,
        realtime=sample_spec.realtime,
        **sample_spec.attrs  # Retain other attributes
    )

    return net_spectrum
