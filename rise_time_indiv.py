"""
AST424 PROJECT - LIGHTCURVE TO RISE TIME ALGORITHM

Written by Luna.
No artificial intelligence was used in the implementation of this code.

This file uses the dictionaries from PLAsTiCC data created in clean_lc.py
to estimate the rise time of each object.
The "rise time" of a supernova lightcurve is defined as the time between 
the supernova's first changes in flux to its peak flux. Both are determined
using SALT2 fitting through the sncosmo library.

This file also plots a histogram of rise times of SNe-Ia and SNe-Iax rise time
for those with less than 10% fractional uncertainty (this is subject to change
as the code gets developed).
"""

from astropy.table import Table
import numpy as np
import sncosmo

from clean_lc import main as clean_lc 
from misc.filters import *
import matplotlib.pyplot as plt

BANDS = ["lsstu", "lsstg", "lsstr", "lssti"]


def fill_table(table, data):
    """
    TODO: write this
    """
    table["time"] = data["time"]
    table["band"] = f"lsst" + data["band"]
    table["flux"] = data["flux"]
    table["fluxerr"] = data["flux_err"]
    table["zp"] = ZERO_POINT # see https://doi.org/10.1051/0004-6361/202245189 
    table["zpsys"] = "ab"    # idem.


def main():
    """
    TODO: write this
    """
    cleans = clean_lc()

    rises = (ia_rise, iax_rise) = (dict(), dict())

    i = 0

    for clean in cleans:
        s = "x" if (i == 1) else ""
        print(f"Computing SNe-Ia{s} rise times...")
        
        for sn in clean:
            if not clean[sn][0].empty:
                # prep model
                model = sncosmo.Model(source='salt2')
                model.set(z=clean[sn][1])

                # reshape data to appropriate format for sncosmo
                ia_table = Table()
                fill_table(ia_table, clean[sn][0])

                # run fit
                # no warnings; we check how many points are actually returned later
                result, fitted_model = sncosmo.fit_lc(ia_table, model,
                                            ['t0', 'x0', 'x1', 'c'], guess_z=False, minsnr=3, warn=False) 

                flat_result = sncosmo.flatten_result(result)

                t0 = fitted_model.source.minphase()
                t0_t0_cov = flat_result["t0_t0_cov"]

                rise_times = dict()

                none_ct = 0
                
                for band in BANDS:  # TODO: lsstz throws an error when called here. why?
                    rise_time = fitted_model.source.peakphase(band) - t0
                    
                    if t0_t0_cov ** (1/2) < 10**(-1): # arbitrary threshold
                        rise_times[band] = rise_time
                    else:
                        rise_times[band] = None
                        none_ct += 1

                    if none_ct < len(BANDS) and flat_result["chisq"] < 200: # non-empty rise time dict + arbitrary chi^2 ceiling
                        rises[i][sn] = [rise_times, flat_result["c"], flat_result["c_c_cov"] ** (1/2)]
        
        print(f"SNe-Ia{s} rise times calculated.")
        i += 1


    print("Plotting rise time data...")
    fig, axs = plt.subplots(5, 1)
    i = 0
    for j in range(len(BANDS)):
        axs[i].hist([ia_rise[sn][0][BANDS[j]] for sn in ia_rise if ia_rise[sn][0][BANDS[j]] is not None], 
                    bins=np.arange(14, 24, 0.04), color="#1F1E33", label="SNe-Ia", alpha=0.5)
        axs[i].hist([iax_rise[sn][0][BANDS[j]] for sn in iax_rise if iax_rise[sn][0][BANDS[j]] is not None], 
                    bins=np.arange(14, 24, 0.04), color="#1AEC55", label="SNe-Iax", alpha=0.5)
        axs[i].legend(loc="upper right", fontsize=16)
        
        axs[i].set_title(f"{BANDS[j]}")
        
        i += 1

    # color plotting
    axs[4].hist([ia_rise[sn][1] for sn in ia_rise if ia_rise[sn][1] / ia_rise[sn][2] >= 50], 
                bins=np.arange(-0.5, 0.5, 0.02), color="#1F1E33", label="SNe-Ia", alpha=0.5)
    axs[4].hist([iax_rise[sn][1] for sn in iax_rise if iax_rise[sn][1] / iax_rise[sn][2] >= 50], 
                bins=np.arange(-0.5, 0.5, 0.02), color="#1AEC55", label="SNe-Iax", alpha=0.5)
    axs[4].legend(loc="upper right", fontsize=16)

    axs[4].set_title("C parameter")

    plt.show()


if __name__ == "__main__":
    main()