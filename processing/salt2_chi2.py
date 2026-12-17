"""
AST424 PROJECT - LIGHTCURVE TO SALT2 PARAMETERS

Written by Luna.
No artificial intelligence was used in the implementation of this code.

This file uses the dictionaries from PLAsTiCC data created in clean_lc.py
to estimate the rise time of each object.
The "rise time" of a supernova lightcurve is defined as the time between 
the supernova's first changes in flux to its peak flux. Both are determined
using SALT2 fitting through the sncosmo library.
"""

import warnings

from astropy.table import Table
import pandas as pd
import sncosmo

from filters import *
from clean_lc import clean_lc 


def fill_table(table, data):
    """
    Fill out astropy table from Pandas DataFrame. Helper for salt2_params, as sncosmo.fit_lc
    requires data be supplied in an astropy table.
    """
    table["time"] = data["time"]
    table["band"] = f"lsst" + data["band"]
    table["flux"] = data["flux"]
    table["fluxerr"] = data["flux_err"]
    table["zp"] = ZERO_POINT # see https://doi.org/10.1051/0004-6361/202245189 
    table["zpsys"] = "ab"    # idem.


def fill_df(df, data):
    """
    Fill df with data in place. Helper to the main function to return 
    chisq and x0 parameters per object ID.
    """
    data_ids = [sn for sn in data if data[sn][2] < 0.002] # reasonable upper bound for x0 data
    data_chisq = [data[sn][0] for sn in data if data[sn][2] < 0.002]
    data_x0 = [data[sn][2] for sn in data if data[sn][2] < 0.002] 

    df.insert(df.shape[1], "object_id", data_ids)
    df.insert(df.shape[1], "chisq", data_chisq)
    df.insert(df.shape[1], "x0", data_x0)


def salt2_params(ia_data, iax_data):
    """
    Main function. Returns a Pandas DataFrame 2uple of object_id,
    chisq (from SNCOSMO), and SALT2 x0 for SNIa and SNIax separately.
    The chi squared value and the x0 parameter were found as the most
    noticeably different properties of SALT2 parameters between SNIa
    and SNIax, which is why they are selected for the return 2uple.
    """
    cleans = clean_lc(ia_data, iax_data)

    chi2 = (ia_chi2, iax_chi2) = (dict(), dict())

    i = 0
    j = 0

    for clean in cleans:
        for sn in clean:
            if not clean[sn][0].empty:
                # prep model
                model = sncosmo.Model(source='salt2')
                model.set(z=clean[sn][1])

                # reshape data to appropriate format for sncosmo
                ia_table = Table()
                fill_table(ia_table, clean[sn][0])

                # run fit
                with warnings.catch_warnings(action="ignore"):
                    result, fitted_model = sncosmo.fit_lc(ia_table, model,
                                                ['t0', 'x0', 'x1', 'c'], guess_z=False, minsnr=3, 
                                                verbose=False, warn=False)

                flat_result = sncosmo.flatten_result(result)

                if 0 < flat_result["chisq"] < 400 and flat_result["x0"] > 0:
                    chi2[i][sn] = [flat_result["chisq"], flat_result["c"], flat_result["x0"], flat_result["x1"], flat_result["x0_x0_cov"] ** 0.5, flat_result["c_c_cov"] ** 0.5]

                if not j % 200:
                    print(f"{j}/{len(cleans[0])+len(cleans[1])}")
                
                j += 1

        i += 1

    # shape dicts into Pandas DataFrames
    ia_df, iax_df = pd.DataFrame(), pd.DataFrame()

    fill_df(ia_df, ia_chi2)
    fill_df(iax_df, iax_chi2)

    return ia_df, iax_df


if __name__ == "__main__":

    import pickle

    with open("data/Ia_z0.2_s0_4000.pkl", "rb") as f:
        ia_data = pickle.load(f)
    with open("data/Iax_z0.2_s0_4000.pkl", "rb") as f:
        iax_data = pickle.load(f)

    ia_salt2, iax_salt2 = salt2_params(ia_data, iax_data)

    print(ia_salt2)
    print(iax_salt2)
