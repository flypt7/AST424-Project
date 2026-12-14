"""
AST424 PROJECT - PEAK MAGNITUDE ALGORITHM

This script contains the method for lightcurve peak magnitude
calculations.
The entirety of this code was developed by Adam with AI use for 
plotting as a Python notebook, converted manually to a Python 
script by Luna. 
"""

import numpy as np
import matplotlib.pyplot as plt
from misc.filters import *
from astropy.cosmology import Planck18

# cosmological model for distance modulus
COSMO = Planck18

def peak_mag(ia_data, iax_data):
    """
    Main function. Returns the peak magnitude dataframes for
    SNIa and SNIax as a 2-tuple.
    """
    # making sure redshift is in the right range
    print("\nType Ia redshift range:",
        ia_data["redshift"].min(),
        ia_data["redshift"].max())

    print("Type Iax redshift range:",
        iax_data["redshift"].min(),
        iax_data["redshift"].max())

    # choosing band and SNR filter
    MIN_SNR = 5

    # getting the peak flux
    def get_peak_flux(obj):
        lc = obj["lightcurve"]

        # only band we choose
        lc = lc[lc["band"] == BAND].copy()

        # getting rid of 0 values
        lc = lc[
            np.isfinite(lc["flux"]) &
            np.isfinite(lc["flux_err"]) &
            (lc["flux_err"] > 0)
        ]

        if len(lc) == 0:
            return np.nan

        # choosing the peak value
        peak = lc.loc[lc["flux"].idxmax()]

        # making sure flux is positive and SNR requirements are met
        if peak["flux"] <= 0:
            return np.nan

        if peak["flux"] / peak["flux_err"] < MIN_SNR:
            return np.nan

        return peak["flux"]


    # finding the peaks on the data
    ia_data["peak_flux_z"] = ia_data.apply(get_peak_flux, axis=1)
    iax_data["peak_flux_z"] = iax_data.apply(get_peak_flux, axis=1)

    # object count
    print("Type Ia passing:", ia_data["peak_flux_z"].notna().sum())
    print("Type Iax passing:", iax_data["peak_flux_z"].notna().sum())


    # calculate apparent magnitude with zeropoint
    ia_data["m_z"] = ZERO_POINT - 2.5 * np.log10(ia_data["peak_flux_z"])
    iax_data["m_z"] = ZERO_POINT - 2.5 * np.log10(iax_data["peak_flux_z"])

    # calculating D_L using redshift and cosmological planck 18 model from astropy
    ia_dist = COSMO.luminosity_distance(
        ia_data["redshift"].to_numpy()
    ).to("pc").value

    iax_dist = COSMO.luminosity_distance(
        iax_data["redshift"].to_numpy()
    ).to("pc").value

    # distance modulus from the D_L just calculated
    ia_mu = 5 * np.log10(ia_dist / 10)
    iax_mu = 5 * np.log10(iax_dist / 10)

    # absolute magnitude calc
    M_ia = ia_data["m_z"] - ia_mu
    M_iax = iax_data["m_z"] - iax_mu

    # showing everything
    print("TYPE Ia")
    print(M_ia.describe())

    print("\nTYPE Iax")
    print(M_iax.describe())

    # removing nan magnitude values
    return (M_ia.dropna(), M_iax.dropna())
