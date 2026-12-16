"""
AST424 PROJECT - MACHINE LEARNING CLASSIFIER

Written by Luna.
No artificial intelligence was used in the implementation of this code.

This file contains the implementation of the machine learning classifier 
of this project using Sci-Kit Learn. The model is trained on SNIa and 
SNIax lightcurve samples from PLAsTiCC for which all noticeably different 
features are calculated. The features are then crossmatched based on 
object_id such that the model is trained exclusively on data points with 
all features not null. 

The features are derived in separate files in the processing directory:
- decline_rate.py           z-band quarter magnitude time
- peak_mag.py               z-band peak magnitude
- salt2_chi2.py             SNCOSMO chisq and SALT2 x0
- second_peak.py            z-band spline second peak detection

Note that rise_time.py is unused because of lack of noticeable differences
between SNIa and SNIax, and is left purely for legacy and personal testing
purposes.
"""

import numpy as np
import pandas as pd
import pickle as pkl
from sklearn.gaussian_process.kernels import RBF
from sklearn.ensemble import HistGradientBoostingClassifier as HGBC

from decline_rate import decline_rate
from peak_mag import peak_mag
from salt2_chi2 import salt2_params
from second_peak import second_peak


def load_samples(ia_path, iax_path):
    """
    Helper to main function. Loads data from Pickle files at the supplied
    paths and returns a 2uple of (SNIa data, SNIax data). 
    """
    with open(ia_path, "rb") as f:
        ia_data = pkl.load(f)

    with open(iax_path, "rb") as f:
        iax_data = pkl.load(f)

    return ia_data, iax_data


def process_match(ia_data, iax_data, join):
    """
    Helper to main function. Processes data using feature analysis scripts
    in the processing directory, and crossmatches data based on the 
    PLAsTiCC object_id field. The join parameter determines whether to 
    perform an inner (training) or outer (testing) join.
    Returns a 3uple of Pandas DataFrames containing SNe with all features 
    not null. The first element is for SNIa objects, the second for SNIax.
    The third object is a Pandas Series of the labels of each object in the
    two dataframes for Sci-Kit training.
    """
    print("Processing decline rate...")
    #ia_dr, iax_dr = decline_rate(ia_data, iax_data)
    #print(ia_dr.shape, iax_dr.shape)

    print("Decline rates processed. Beginning peak magnitude calculation...")
    ia_pm, iax_pm = peak_mag(ia_data, iax_data)
    print(ia_pm.shape, iax_pm.shape)

    print("Peak magnitudes calculated. Beginning SALT2 parameter fitting...")
    ia_salt2, iax_salt2 = salt2_params(ia_data, iax_data) 
    print(ia_salt2.shape, iax_salt2.shape)

    print("SALT2 parameters fitted. Beginning second peak detection...")
    #ia_2pk, iax_2pk = second_peak(ia_data, iax_data)
    #print(ia_2pk.shape, iax_2pk.shape)

    print("Second peak detection complete. All features found.")
    print("Beginning feature crossmatching...")

    #ia_crossmatches = ia_dr.merge(ia_pm, how=join, on="object_id").merge(ia_salt2, how=join, on="object_id").merge(ia_2pk, how=join, on="object_id").copy()
    #iax_crossmatches = iax_dr.merge(iax_pm, how=join, on="object_id").merge(iax_salt2, how=join, on="object_id").merge(iax_2pk, how=join, on="object_id").copy()

    ia_crossmatches = ia_pm.merge(ia_salt2, how=join, on="object_id").copy()
    iax_crossmatches = iax_pm.merge(iax_salt2, how=join, on="object_id").copy()

    labels = pd.concat([ia_crossmatches["obj_type"], iax_crossmatches["obj_type"]]).copy()

    # NOTE: you can drop any extra columns unused for training here for quick tests
    ia_crossmatches = ia_crossmatches.drop(columns=["obj_type", "object_id"])
    iax_crossmatches = iax_crossmatches.drop(columns=["obj_type", "object_id"])

    print(ia_crossmatches)

    return ia_crossmatches, iax_crossmatches, labels


def main(ia_path, iax_path):
    """
    Main ML Classifier function. Trains the model on processed PLAsTiCC
    data and tests it on additional data points not used for training
    purposes. 
    """

    # load data from sample files (see data/data_spl.py for more info)
    ia_data, iax_data = load_samples(ia_path, iax_path)

    qtest_ia = ia_data.sample(400).copy()
    qtest_iax = iax_data.sample(400).copy()

    # process data and crossmatch into one Pandas DataFrame
    ia_crossmatches, iax_crossmatches, labels = process_match(ia_data, iax_data, "inner")

    train_data = pd.concat([ia_crossmatches, iax_crossmatches])

    # create and train the sklearn model
    hgbc = HGBC().fit(train_data, labels)

    print(hgbc.score(train_data, labels))

    qtest_ia_crossmatch, qtest_iax_crossmatch, _ = process_match(qtest_ia, qtest_iax, "outer")

    ia_results = hgbc.predict(qtest_ia_crossmatch)
    iax_results = hgbc.predict(qtest_iax_crossmatch)

    ia_probs = hgbc.predict_proba(qtest_ia_crossmatch)
    iax_probs = hgbc.predict_proba(qtest_iax_crossmatch)

    ia_correct, iax_correct = 0, 0
    ia_ct, iax_ct = 0, 0

    for elem in ia_results:
        ia_ct += 1
        if elem == "SNIa":
            ia_correct += 1

    for elem in iax_results:
        iax_ct += 1
        if elem == "SNIa":
            iax_correct += 1 

    ia_rate = ia_correct / ia_ct
    iax_rate = iax_correct / iax_ct

    print(ia_results)
    print(ia_probs, "\n")

    print(iax_results)
    print(iax_probs, "\n")

    print(ia_rate, ";", iax_rate)

    return ia_rate, iax_rate


if __name__ == "__main__":
    main("data/Ia_z0.2_s0_4000.pkl", "data/Iax_z0.2_s0_4000.pkl")