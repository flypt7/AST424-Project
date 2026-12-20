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
- peak_mag.py               z-band peak magnitude
- salt2_chi2.py             SALT2 x0 (amplitude)

Note that decline_rate.py and second_peak.py, and rise_time.py, are unused 
because of very low sample throughput and lack of noticeable differences 
between SNIa and SNIax respectively. They are left purely for legacy and 
personal testing purposes.

The location of the data set files to use should be specified as IA_PATH
and IAX_PATH for SNIa and SNIax respectively. See data/data_spl.py for
data set file generation.

The number of classifier runs to perform can be changed by modifying the
NUM_TESTS variable. The files to use for data set sampling can also be 
changed by modifying the path in the main function call.

After the classifier runs, the script generates average performance 
statistics of the classifier, including correct classification rates and
prediction probabilities, including standard errors. This data is then saved
as a confusion matrix image and a .txt log at the specified SAVE_PATH with 
the specified CMATRIX_FNAME and LOG_FNAME filenames respectively.
"""

import os
import sys
import inspect

PWD = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))

ROOT = os.path.abspath(os.path.join(PWD, os.pardir))
sys.path.insert(0, ROOT)

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle as pkl
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.ensemble import HistGradientBoostingClassifier as HGBC

from decline_rate import decline_rate
from peak_mag import peak_mag
from salt2_chi2 import salt2_params
from second_peak import second_peak

##########
# CUSTOM RUN VARIABLES
##########

# data .pkl file paths from the root directory of the repository
IA_PATH, IAX_PATH = "data/Ia_z0.2_s0_2000.pkl", "data/Iax_z0.2_s0_2000.pkl"

NUM_TESTS       = 5                         # how many classifier test runs
TRAIN_FRAC      = 0.8                       # fraction of sample data to use for training
SAVE_PATH       = f"{ROOT}/output/ml"       # where to save classifier run results

# saved file names (appended to path, don't include extension)
CMATRIX_FNAME   = f"cmatrix_{NUM_TESTS}run"
LOG_FNAME       = f"log_{NUM_TESTS}run"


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
    #print("Processing decline rate...")
    #ia_dr, iax_dr = decline_rate(ia_data, iax_data)
    #print(ia_dr.shape, iax_dr.shape)
    #print("Decline rates processed.")
    
    print("Beginning peak magnitude calculation...")
    ia_pm, iax_pm = peak_mag(ia_data, iax_data)
    print(ia_pm.shape, iax_pm.shape)
    print("Peak magnitudes calculated.\n")
    
    print("Beginning SALT2 parameter fitting...")
    ia_salt2, iax_salt2 = salt2_params(ia_data, iax_data) 
    print(ia_salt2.shape, iax_salt2.shape)
    print("SALT2 parameters fitted.\n")
    
    #print("Beginning second peak detection...")
    #ia_2pk, iax_2pk = second_peak(ia_data, iax_data)
    #print(ia_2pk.shape, iax_2pk.shape)

    #print("Second peak detection complete. All features found.")
    print("Beginning feature crossmatching...")

    ia_crossmatches = ia_pm.merge(ia_salt2, how=join, on="object_id")#.merge(ia_dr, how=join, on="object_id")#.merge(ia_2pk, how=join, on="object_id").copy()
    iax_crossmatches = iax_pm.merge(iax_salt2, how=join, on="object_id")#.merge(iax_dr, how=join, on="object_id")#.merge(iax_2pk, how=join, on="object_id").copy()

    labels = pd.concat([ia_crossmatches["obj_type"], iax_crossmatches["obj_type"]]).copy()

    ia_crossmatches = ia_crossmatches.drop(columns=["obj_type", "object_id"])
    iax_crossmatches = iax_crossmatches.drop(columns=["obj_type", "object_id"])

    print("Crossmatching complete.\n")

    return ia_crossmatches, iax_crossmatches, labels


def detection_rate(data, label):
    """
    Helper to main function. Return the correct detection rate of data as belonging
    to the category with label.
    """
    correct = 0
    ct = 0

    for elem in data:
        ct += 1
        if elem == label:
            correct += 1

    return correct / ct


def write_results(file, rates, probs, train_cts, test_cts):
    """
    Helper to main function. Write ML classifier results to file.
    """
    file.write("ML Classifier Results\n-------------------------\n\n")

    for i in range(len(rates[0])):
        file.write(f"Run {i+1}\n\n")

        file.write("Training data count:\n")
        file.write(f"SNIa:\t{train_cts[i][0]} objects\nSNIax:\t{train_cts[i][1]} objects\n\n")

        file.write("Testing data count:\n")
        file.write(f"SNIa:\t{test_cts[i][0]} objects\nSNIax:\t{test_cts[i][1]} objects\n\n")

        file.write("Correct classification rate:\n")
        file.write(f"SNIa:\t{rates[0][i]:.4f}\nSNIax:\t{rates[1][i]:.4f}\n\n")
        
        file.write("Average prediction probabilities:\n")
        file.write(f"SNIa:\t{probs[0][i]:.4f}\nSNIax:\t{probs[1][i]:.4f}\n\n")

    file.write("\nAggregated results\n\n")
    
    file.write("Correct classification rate:\n")
    file.write(f"SNIa:\t{np.mean(rates[0]):.4f} err {np.std(rates[0]):.4f}\nSNIax:\t{np.mean(rates[1]):.4f} err {np.std(rates[1]):.4f}\n\n")
    
    file.write("Average prediction probabilities:\n")
    file.write(f"SNIa:\t{np.mean(probs[0]):.4f} err {np.std(probs[0]):.4f}\nSNIax:\t{np.mean(probs[1]):.4f} err {np.std(probs[1]):.4f}\n")


def main(ia_path, iax_path, train_frac):
    """
    Main ML Classifier function. Trains nad tests the model on processed PLAsTiCC
    data at the train-to-test ratio supplied in the arguments with train_frac. 
    """
    if not 0 <= train_frac <= 1:
        print("Invalid train_frac value. Ensure it is between 0 and 1 exclusive.")
        return
    
    # load data from sample files (see data/data_spl.py for more info)
    ia_data, iax_data = load_samples(ia_path, iax_path)
    
    # keep all data processing to copy of data, to maintain original raw data
    ia_proc, iax_proc = ia_data.sample(frac=train_frac).copy(), iax_data.sample(frac=train_frac).copy()

    # 20% test data - exclude processing data from original raw
    ia_test = ia_data[~ia_data["object_id"].isin(ia_proc["object_id"])].copy()
    iax_test = iax_data[~iax_data["object_id"].isin(iax_proc["object_id"])].copy()

    print("\n-----PROCESSING TRAINING DATA-----\n")
    
    # process training data and crossmatch into one Pandas DataFrame
    # we use an inner join to only get training points with all features 
    ia_crossmatches, iax_crossmatches, labels = process_match(ia_proc, iax_proc, "inner")
    train_data = pd.concat([ia_crossmatches, iax_crossmatches])

    print("\n-----PROCESSING TEST DATA-----\n")

    # process test data features
    # we use an outer join to get as many testing points as possible 
    test_ia_crossmatch, test_iax_crossmatch, _ = process_match(ia_test, iax_test, "outer")

    print("\n-----TRAINING & TESTING MODEL-----\n")

    print("Training data count:")
    print("SNIa:\t", f"{ia_crossmatches.shape[0]} objects", "\nSNIax:\t", f"{iax_crossmatches.shape[0]} objects\n")

    train_ct = (ia_crossmatches.shape[0], iax_crossmatches.shape[0])

    # create and train the sklearn model
    hgbc = HGBC().fit(train_data, labels)
    print(f"Model score: {hgbc.score(train_data, labels)}\n")

    print("Testing data count:")
    print("SNIa:\t", f"{test_ia_crossmatch.shape[0]} objects", "\nSNIax:\t", f"{test_iax_crossmatch.shape[0]} objects")

    test_ct = (test_ia_crossmatch.shape[0], test_iax_crossmatch.shape[0])

    # classify test data
    ia_results = hgbc.predict(test_ia_crossmatch)
    iax_results = hgbc.predict(test_iax_crossmatch)

    ia_probs = hgbc.predict_proba(test_ia_crossmatch)
    iax_probs = hgbc.predict_proba(test_iax_crossmatch)

    # detection rate + average correct prediction probability
    ia_rate, iax_rate = detection_rate(ia_results, "SNIa"), detection_rate(iax_results, "SNIax")
    ia_avg_prob, iax_avg_prob = np.mean(ia_probs, axis=0)[0], np.mean(iax_probs, axis=0)[1]

    print("\n-----MODEL RESULTS-----\n")
    print("Correct classification rate:")
    print("SNIa:\t", f"{ia_rate:.4f}", "\nSNIax:\t", f"{iax_rate:.4f}\n")

    print("Average prediction probabilities:")
    print("SNIa:\t", f"{ia_avg_prob:.4f}", "\nSNIax:\t", f"{iax_avg_prob:.4f}\n")

    return ia_rate, iax_rate, ia_avg_prob, iax_avg_prob, train_ct, test_ct


if __name__ == "__main__":

    ia_rates, iax_rates, ia_avg_probs, iax_avg_probs = [], [], [], []

    train_cts = []
    test_cts = []

    for i in range(NUM_TESTS):
        print(f"------------------------\n         RUN {i+1}\n------------------------")
        
        ia_rate, iax_rate, ia_avg_prob, iax_avg_prob, train_ct, test_ct = main(IA_PATH, IAX_PATH, TRAIN_FRAC)

        ia_rates.append(ia_rate)
        iax_rates.append(iax_rate)
        ia_avg_probs.append(ia_avg_prob)
        iax_avg_probs.append(iax_avg_prob)

        train_cts.append(train_ct)
        test_cts.append(test_ct)

    print("------------------------\n  AGGREGATE STATISTICS\n------------------------")

    ia_rates, iax_rates = np.array(ia_rates), np.array(iax_rates)
    ia_avg_probs, iax_avg_probs = np.array(ia_avg_probs), np.array(iax_avg_probs)

    # classification rate statistics
    ia_avg_rate, iax_avg_rate = np.mean(ia_rates), np.mean(iax_rates)
    ia_rate_err, iax_rate_err = np.std(ia_rates), np.std(iax_rates)

    ia_avg_avg, iax_avg_avg = np.mean(ia_avg_probs), np.mean(iax_avg_probs)
    ia_avg_err, iax_avg_err = np.std(ia_avg_probs), np.std(iax_avg_probs)

    print("\n-----FINAL MODEL RESULTS-----\n")
    
    print("Correct classification rate:")
    print("SNIa:\t", f"{ia_avg_rate:.4f} ± {ia_rate_err:.4f}", "\nSNIax:\t", f"{iax_avg_rate:.4f} ± {iax_rate_err:.4f}\n")

    print("Average prediction probabilities:")
    print("SNIa:\t", f"{ia_avg_avg:.4f} ± {ia_avg_err:.4f}", "\nSNIax:\t", f"{iax_avg_avg:.4f} ± {iax_avg_err:.4f}\n")

    # confusion matrix plotting
    cmatrix = np.ndarray((2, 2))
    cmatrix[0][0], cmatrix[0][1] = ia_avg_rate, 1 - ia_avg_rate
    cmatrix[1][0], cmatrix[1][1] = 1 - iax_avg_rate, iax_avg_rate

    labels = ["SNIa", "SNIax"]

    cmatrix_display = ConfusionMatrixDisplay(confusion_matrix=cmatrix, display_labels=labels)
    cmatrix_display.plot()

    plt.savefig(f"{SAVE_PATH}/{CMATRIX_FNAME}.png")

    print(f"Confusion matrix saved to {SAVE_PATH}/{CMATRIX_FNAME}.png.\n" +
          "Any data previously in the file was overwritten.")

    # save results to text file
    results_file = open(f"{SAVE_PATH}/{LOG_FNAME}.txt", "w")
    write_results(results_file, [ia_rates, iax_rates], [ia_avg_probs, iax_avg_probs],
                  train_cts, test_cts)
    results_file.close()

    print(f"Text results saved to {SAVE_PATH}/{LOG_FNAME}.txt.\n" +
          "Any data previously in the file was overwritten.")

