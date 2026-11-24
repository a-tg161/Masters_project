import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import curve_fit
from scipy import stats
import scipy.constants as pc
import astropy.units as u
from astropy.io import fits
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.table import vstack
from astropy.cosmology import FlatLambdaCDM
from scipy.stats import ttest_rel
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.ticker import AutoMinorLocator
import os
from matplotlib.gridspec import GridSpec
import h5py
import emcee
import corner
import math
from functools import partial

PLOT_PATH = "/nvme/scratch/work/econnick/plots/Schechter_corner_plots"


def weighted_reduced_chi_squared(y_obs, y_err_low, y_err_high, y_model, n_params,
                                  x_obs=None, x_err_low=None, x_err_high=None,
                                  gradient=None):
    """
    Calculate the reduced chi-squared for data with asymmetric uncertainties,
    optionally including x uncertainties projected onto y via the model gradient.

    Parameters
    ----------
    y_obs : array_like
        Observed y values.
    y_err_low : array_like
        Lower (negative) uncertainties on y.
    y_err_high : array_like
        Upper (positive) uncertainties on y.
    y_model : array_like
        Model predictions.
    n_params : int
        Number of fitted parameters.
    x_obs : array_like, optional
        Observed x values. Required if x_err_low/x_err_high are given.
    x_err_low : array_like, optional
        Lower (negative) uncertainties on x. If None, treated as zero.
    x_err_high : array_like, optional
        Upper (positive) uncertainties on x. If None, treated as zero.
    gradient : float, optional
        Local gradient of the model (dy/dx), used to project x uncertainty
        onto y. Required if x uncertainties are non-zero.

    Returns
    -------
    chi2_red : float
        Reduced chi-squared.
    """

    y_obs = np.asarray(y_obs, dtype=float)
    y_model = np.asarray(y_model, dtype=float)
    y_err_low = np.asarray(y_err_low, dtype=float)
    y_err_high = np.asarray(y_err_high, dtype=float)

    # Use the appropriate uncertainty depending on which side of the data
    sigma_y = np.where(y_model > y_obs, y_err_high, y_err_low)

    # Handle x uncertainties, if provided
    if x_err_low is None:
        x_err_low = np.zeros_like(y_obs)
    else:
        x_err_low = np.asarray(x_err_low, dtype=float)

    if x_err_high is None:
        x_err_high = np.zeros_like(y_obs)
    else:
        x_err_high = np.asarray(x_err_high, dtype=float)

    # If x errors are all zero, skip the x-error projection entirely —
    # this avoids requiring x_obs/gradient when there's nothing to project
    if np.all(x_err_low == 0) and np.all(x_err_high == 0):
        sigma = sigma_y
    else:
        if x_obs is None or gradient is None:
            raise ValueError("x_obs and gradient must be provided when x uncertainties are non-zero.")

        x_obs = np.asarray(x_obs, dtype=float)
        sigma_x = np.where(y_model > y_obs, x_err_high, x_err_low)

        # project x uncertainty onto y using the model gradient, combine in quadrature
        sigma = np.sqrt(sigma_y**2 + (gradient * sigma_x)**2)

    chi2 = np.sum(((y_obs - y_model) / sigma) ** 2)

    dof = len(y_obs) - n_params
    if dof <= 0:
        raise ValueError("Degrees of freedom must be positive.")

    chi2_red = chi2 / dof

    return chi2_red


def format_value_uncertainty(value, upper_err, lower_err):
    """
    Format a value with asymmetric uncertainties using standard
    significant-figure rules (PDG rounding: 1 sig fig, or 2 if the
    leading digit is 1 or 2).

    Parameters
    ----------
    value : float
        Central value.
    upper_err : float
        +1 sigma uncertainty.
    lower_err : float
        -1 sigma uncertainty.

    Returns
    -------
    value_str, upper_str, lower_str : str
        Formatted value and uncertainties, all rounded to a consistent
        number of decimal places.
    """

    if upper_err == 0 and lower_err == 0:
        return f"{value:.3f}", "0", "0"

    def get_decimals(err):
        if err == 0:
            return 0
        exponent = math.floor(math.log10(abs(err)))
        first_digit = int(abs(err) / 10**exponent)
        sig_figs = 2 if first_digit in [1, 2] else 1
        return -(exponent - (sig_figs - 1))

    # decide precision using whichever error needs more decimal places,
    # so neither error gets rounded away to zero
    decimals = max(get_decimals(upper_err), get_decimals(lower_err))

    value_rounded = round(value, decimals)
    upper_rounded = round(upper_err, decimals)
    lower_rounded = round(lower_err, decimals)

    fmt = f"{{:.{max(decimals, 0)}f}}"

    return fmt.format(value_rounded), fmt.format(upper_rounded), fmt.format(lower_rounded)


def schechter_function(x, alpha, log_mstar, log_phistar):
    """
    x is log(stellar mass) observed values.
    Output is y, where y is log SMF.

    Here, alpha and log_mstar are fixed to the valus from the previous z bin schechter fit.
    """

    # y = np.log(10) * (10**log_phistar) * np.exp( -10**( x - log_mstar)) * ( 10**( x - log_mstar) )**(alpha + 1)

    y = np.log10(np.log(10)) + log_phistar + ( (1 / np.log(10)) * -10**( x - log_mstar) ) + (alpha + 1) * (x - log_mstar)

    return y


def _parse_err(err, n):
    """
    Normalize an error specification into (err_lo, err_hi) arrays of length n.

    Accepted forms for `err`:
      - None                            -> zeros (no error)
      - scalar or 1D array of length n  -> symmetric error (same as before)
      - [err_high, err_low]             -> asymmetric error; each of
        err_high/err_low can be a scalar (applied to all points) or a
        length-n array (per-point)

    Returned lo/hi are positive distances from the central value
    (lower bound = value - lo, upper bound = value + hi).
    """
    if err is None:
        return np.zeros(n), np.zeros(n)

    # Asymmetric: [err_high, err_low]
    if isinstance(err, (list, tuple)) and len(err) == 2:
        hi = np.asarray(err[0], dtype=float) 
        lo = np.asarray(err[1], dtype=float)
        if hi.ndim == 0:
            hi = np.full(n, float(hi))
        if lo.ndim == 0:
            lo = np.full(n, float(lo))
        return lo.copy(), hi.copy()

    # Symmetric: scalar or array, same as before
    arr = np.asarray(err, dtype=float)
    if arr.ndim == 0:
        arr = np.full(n, float(arr))
    return arr.copy(), arr.copy()


def fit_smf_mcmc_last_bin(corner_path, x_in, y_in, alpha_samples, log_mstar_samples, x_err=None, y_err=None, x_pivot=None,
                n_walkers=32, n_steps=5000, plot=True):
    """
    Bayesian gaussian fit without intrinsic scatter,
    supporting asymmetric measurement errors in both x and y (but we have none here).

    x_err / y_err each accept:
      - None, a scalar, or a 1D array of length N (symmetric errors, same
        as before), OR
      - [err_high, err_low] for asymmetric errors, where each of
        err_high/err_low is a scalar (applied to every point) or a
        length-N array (per-point).

    alpha:
        - The alpha value outputted from the previous schechter fit
    log_mastar:
        - The mstar value outputted from the previous schechter fit

    Asymmetric-error handling
    --------------------------
    Each data point's error distribution is modeled as a split-normal
    (two-piece Gaussian): width `sigma_lo` below the measured value and
    `sigma_hi` above it. At every MCMC step, for each point we compare the
    model prediction to the data (delta = model - data) and pick the
    error side consistent with that comparison:
        delta >= 0  ->  use the "hi" error (model sits above the data)
        delta <  0  ->  use the "lo" error (model sits below the data)
    This is applied to both the y errors and the x errors (the latter
    projected into y-space via the slope, m^2 * xerr^2, as in the
    symmetric case). This is the standard practical approximation for
    asymmetric errors in a likelihood — it is exact only when the true
    error distribution really is split-normal, but works well in general
    and reduces to the ordinary symmetric-error likelihood when lo == hi.
    The intrinsic scatter term sigma_int is kept symmetric.
    """
    # --- Step 1: Data Cleaning & Pivot Handling ---
    x = np.asarray(x_in, dtype=float)
    y = np.asarray(y_in, dtype=float)
    n = len(x)

    xe_lo, xe_hi = _parse_err(x_err, n)
    ye_lo, ye_hi = _parse_err(y_err, n)
    # xe_lo = np.zeros(n)
    # xe_hi = np.zeros(n)
    # ye_lo = np.zeros(n)
    # ye_hi = np.zeros(n)
    # My basic version of _parse_err function 

    xp = 0.0 if x_pivot is None else x_pivot

    mask = (
        np.isfinite(x) & np.isfinite(y)
        & np.isfinite(xe_lo) & np.isfinite(xe_hi)
        & np.isfinite(ye_lo) & np.isfinite(ye_hi)
    )

    x = x[mask]
    y = y[mask]
    xe_lo, xe_hi = xe_lo[mask], xe_hi[mask]
    ye_lo, ye_hi = ye_lo[mask], ye_hi[mask]
    n = len(x)
    
    
    # Guard against zero/negative error entries (keeps likelihood well-defined)
    xe_lo = np.where(xe_lo <= 0, 1e-10, xe_lo)
    xe_hi = np.where(xe_hi <= 0, 1e-10, xe_hi)
    ye_lo = np.where(ye_lo <= 0, 1e-10, ye_lo)
    ye_hi = np.where(ye_hi <= 0, 1e-10, ye_hi)


    if len(x) < 2:
        raise ValueError("Not enough finite data points.")

    # --- Step 2: Robust Initial Guess ---

    # Prior limits from Harvey 2025
    min_phistar, max_phistar = -6, -2 # ---- changed

    alpha_med = np.percentile(alpha_samples, 50)
    log_mstar_med = np.percentile(log_mstar_samples, 50)

    try:
        # Fix to alpha_med and log_mstar_med
        popt, pcov = curve_fit(
            lambda x, log_phistar: schechter_function(x, alpha_med, log_mstar_med, log_phistar), 
            x - xp, 
            y, 
            p0=[-5.0], 
            bounds=([-10, -2.0])
            )
        
        guess_phistar = popt
        print("Guess phi_star = ", popt)
        # print(f"Guesses: phi_star = {guess_phistar:.3f}")
        print(f"Fixed params: alpha = {alpha_med:.3f}, log_mstar = {log_mstar_med:.3f}")
    
    except np.linalg.LinAlgError:
        guess_phistar = -5.0 # just rough values from Tom's work, these are z dependent

    if (min_phistar > guess_phistar) or (guess_phistar > max_phistar):
        guess_phistar = -5.0

    # guess_std = np.std(y - gaussian_function(x-xp, guess_sig, guess_mu, guess_amp))

    # --- Step 3: MCMC Functions (3 parameters: m, c, sigma_int) ---
    def log_likelihood(theta, x, y, xerr_lo, xerr_hi, yerr_lo, yerr_hi, xp):
        log_phistar = theta
        # if sigma_int <= 0: this was one of the params
        #    return -np.inf

        model = schechter_function(x, alpha_med, log_mstar_med, log_phistar)
        delta = model - y  # positive => model above data

        y_err = np.where(delta >= 0, yerr_hi, yerr_lo)
        x_err = np.where(delta >= 0, xerr_hi, xerr_lo)

        n = len(x) # no. of data points

        ln_L = -0.5 * np.sum(np.log(2 * np.pi * y_err**2)) - 0.5 * np.sum(((y - model) / y_err)**2)
        # ln_L = - (n/2) * np.log(2*np.pi) - n * np.log(sig) - 0.5 * np.sum( ((delta - mu)  / sig)**2)

        return ln_L

    def log_prior(theta): 
        """
        Uses flat uniform prior.
        """
        log_phistar = theta
        if min_phistar < log_phistar < max_phistar:
            return 0 # This is return 0 for flat uniform prior
        return -np.inf

    def log_probability(theta, x, y, xerr_lo, xerr_hi, yerr_lo, yerr_hi, xp):
        lp = log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        ll = log_likelihood(theta, x, y, xerr_lo, xerr_hi, yerr_lo, yerr_hi, xp)
        return lp + ll if np.isfinite(ll) else -np.inf

    # --- Step 4: Run MCMC ---
    ndim = 1
    # initial = np.array([guess_sig, guess_mu, guess_amp if guess_std > 0 else 0.1]) old
    initial = np.array([guess_phistar])
    pos = initial + 1e-4 * np.random.randn(n_walkers, ndim)

    sampler = emcee.EnsembleSampler(
        n_walkers, ndim, log_probability,
        args=(x, y, xe_lo, xe_hi, ye_lo, ye_hi, xp)
    )
    sampler.run_mcmc(pos, n_steps, progress=True)

    flat_samples = sampler.get_chain(discard=1000, thin=15, flat=True)

    x_range = np.linspace(x.min(), x.max(), 100)

    phistar_samples = flat_samples[:, 0]
    # ------------------------------------------------------ intrinsic scatter was a parameter here but we are fitting to a histogram

    models = schechter_function((x_range - xp), alpha_samples[:, np.newaxis], log_mstar_samples[:, np.newaxis], phistar_samples[:, np.newaxis])

    phistar_med = np.median(flat_samples, axis=0)

    # Now using fixed posterior of alpha_samples and log_mstar_samples to extract lower, med, and upper bound of schechter function
    lower_bound = np.percentile(models, 16, axis=0)
    med_bound = np.percentile(models, 50, axis=0)
    upper_bound = np.percentile(models, 84, axis=0)

    corner_plot_samples = np.empty((len(flat_samples), 3))
    for i in range(len(phistar_samples)):
        corner_plot_samples[i,0] = alpha_samples[i]
        corner_plot_samples[i,1] = log_mstar_samples[i]
        corner_plot_samples[i,2] = phistar_samples[i]

    # --- Step 5: Visualization ---
    if plot:
        """
        plt.figure(figsize=(8, 6))
        print(f"Median sigma: {sig_med:.3f}, mean: {mu_med:.3f}, amplitude: {amp_med:.3f}")

        # matplotlib expects asymmetric errors as [lower_distances, upper_distances]
        # ax.errorbar(x, y, xerr=[xe_lo, xe_hi], yerr=[ye_lo, ye_hi], fmt=".k", alpha=0.4, label="Data", zorder=1)
        
        plt.fill_between(x_range, lower_bound, upper_bound, color="royalblue", alpha=0.3, label=r"1$\sigma$ Confidence")
        plt.plot(x_range, gaussian_function((x_range - xp), sig_med, mu_med), color="darkblue", lw=2, label="Median Fit")
        plt.legend()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()
        """
        print("No corner plot because it doesn't work for some reason.")
        labels = [r"alpha $\alpha$", r"$\log_{10}(M_\star)$", r"$\log_{10}(\phi_\star)$"]
        # corner.corner(corner_plot_samples, labels=labels, truths=[alpha_med, log_mstar_med, phistar_med], show_titles=True)
        # plt.savefig(corner_path, dpi=150)
        # plt.show()

    discrete_y_model = schechter_function(x, alpha_med, log_mstar_med, phistar_med)

    red_chi2 = weighted_reduced_chi_squared(y_obs=y, y_err_low=ye_lo, y_err_high=ye_hi, 
                                            y_model=discrete_y_model, n_params=ndim,
                                            x_obs=x)
    
    print(rf"Reduced chi squared = {red_chi2:.3f}")

    results = {
        "alpha_median": alpha_med,
        "alpha_samples": alpha_samples,
        "mstar_samples": log_mstar_samples,
        "mstar_median": log_mstar_med,
        "phistar_samples": phistar_samples, 
        "phistar_median": phistar_med,
        "lower_bound": lower_bound,
        "med_bound": med_bound,
        "upper_bound": upper_bound,
        "alpha_16": np.percentile(alpha_samples, 16),
        "alpha_84": np.percentile(alpha_samples, 84),
        "mstar_16": np.percentile(log_mstar_samples, 16),
        "mstar_84": np.percentile(log_mstar_samples, 84),
        "phistar_16": np.percentile(phistar_samples, 16),
        "phistar_84": np.percentile(phistar_samples, 84),
        "x_range": x_range,
        "x_pivot": xp,
        "red_chi2": red_chi2,
    }

    return results

def plotting_schechter_function(results, ax):

    """
    Parameters
    ----------
    results : arrays
        some shit
    ax : axes
        plotting
    """

    alpha_med = results["alpha_median"]
    alpha_16 = results["alpha_16"]
    alpha_84 = results["alpha_84"]
    mstar_med = results["mstar_median"]
    mstar_16 = results["mstar_16"]
    mstar_84 = results["mstar_84"]
    phistar_med = results["phistar_median"]
    phistar_16 = results["phistar_16"]
    phistar_84 = results["phistar_84"]
    lower_bound = results["lower_bound"]
    med_bound = results["med_bound"]
    upper_bound = results["upper_bound"]
    x_range = results["x_range"]

    ax.fill_between(x_range, lower_bound, upper_bound, color="royalblue", alpha=0.3, label=r"1$\sigma$ Confidence")
    ax.plot(x_range, med_bound, color="darkblue", lw=2, label="Median Schechter Fit")