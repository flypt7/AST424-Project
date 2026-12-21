"""
AST424 PROJECT - DECLINE RATE ALGORITHMS

This script contains all the methods to measure decline rate. 
The entirety of this code was developed by Yibo in part with 
ChatGPT as a Python notebook, converted manually to a Python 
script by Luna. 
"""

##########
# IMPORTS + DATA
##########

import numpy as np
import pickle
import pandas as pd
from IPython.display import display

from filters import *


##########
# LIGHTCURVE CLEANING
##########

def clean_lightcurve(lc):
    keep = (
        (lc["time"] > 0)
        & np.isfinite(lc["time"])
        & np.isfinite(lc["flux"])
        & np.isfinite(lc["flux_err"])
        & (lc["flux_err"] > 0)
    )
    return lc.loc[keep].sort_values("time").copy()


def passes_coverage(obj, band="z"):
    lc = clean_lightcurve(obj["lightcurve"])
    lc = lc.loc[lc["band"] == band]

    if len(lc) < 5:
        return False

    t = lc["time"].to_numpy(dtype=float)
    flux = lc["flux"].to_numpy(dtype=float)
    err = lc["flux_err"].to_numpy(dtype=float)
    snr = flux / err

    primary = np.argmax(flux)
    if snr[primary] < 5:
        return False

    phase = (t - t[primary]) / (1 + obj["redshift"])
    good = snr >= 3

    return (
        np.any(good & (phase >= 15) & (phase < 30)) # since we are interested in the magnitude 15 days after peak
        
    )


def coverage_sample(sample, band="z"):
    keep = [passes_coverage(obj, band) for _, obj in sample.iterrows()]
    return sample.loc[keep].copy()


##########
# NEAREST Z
##########


def nearest_z_observation(obj):
    lc = clean_lightcurve(obj["lightcurve"])
    lc = lc.loc[lc["band"] == "z"].sort_values("time")
    if lc.empty:
        return {"status": "no_z_data"}

    z = obj["redshift"]
    if not np.isfinite(z) or z < 0:
        return {"status": "invalid_redshift"}

    t = lc["time"].to_numpy(dtype=float)
    f = lc["flux"].to_numpy(dtype=float)
    err = lc["flux_err"].to_numpy(dtype=float)

    peak = np.argmax(f)
    if f[peak] / err[peak] < 5:
        return {"status": "low_peak_snr"}

    phase = (t - t[peak]) / (1 + z)
    after = np.flatnonzero(phase > 0)
    if after.size == 0:
        return {"status": "no_postpeak_observation"}

    # Select by time alone. An exact tie goes to the earlier observation.
    j = after[np.argmin(np.abs(phase[after] - 15))]
    result = {
        "day_after_peak": phase[j],
        "distance_from_day15": abs(phase[j] - 15),
        "point_snr": f[j] / err[j],
    }

    # If the nearest flux is nonpositive, its magnitude is undefined.
    # Keep that status rather than substituting a more distant point.
    if f[j] <= 0:
        return {**result, "status": "nonpositive_nearest_flux"}

    return {
        **result,
        "status": "measured",
        "delta_mag": 2.5 * np.log10(f[peak] / f[j]),
    }


##########
# QUARTER GAP METHOD
##########


def measure_quarter_time(obj):
    lc = pd.DataFrame(obj["lightcurve"]).copy()
    lc = lc.loc[lc["band"] == BAND, ["time", "flux", "flux_err"]]
    lc = lc.apply(pd.to_numeric, errors="coerce")
    lc = lc.replace([np.inf, -np.inf], np.nan).dropna()
    lc = lc.loc[(lc["time"] > 0) & (lc["flux_err"] > 0)].sort_values("time")

    if lc.empty:
        return {"status": "no_valid_data"}

    # Combine measurements at identical times using inverse-variance weights.
    lc["w"] = 1 / lc["flux_err"]**2
    lc["wf"] = lc["w"] * lc["flux"]
    epochs = lc.groupby("time", sort=True)[["w", "wf"]].sum()
    t = epochs.index.to_numpy(dtype=float)
    f = (epochs["wf"] / epochs["w"]).to_numpy()
    err = (1 / np.sqrt(epochs["w"])).to_numpy()

    peak = np.argmax(f)
    if f[peak] / err[peak] < MIN_PEAK_SNR:
        return {"status": "low_peak_snr"}
    if peak == len(f) - 1:
        return {"status": "no_postpeak_data"}

    day = (t - t[peak]) / (1 + float(obj["redshift"]))
    threshold = 0.25 * f[peak]

    # First post-peak measurement at or below one quarter of peak flux.
    below = np.flatnonzero(f[peak + 1:] <= threshold)
    if below.size == 0:
        return {"status": "no_observed_crossing"}

    j = peak + 1 + below[0]
    i = j - 1
    gap = day[j] - day[i]
    result = {"day_above": day[i], "day_at_or_below": day[j], "gap_days": gap}

    if gap > MAX_GAP:
        return {**result, "status": "crossing_gap_too_wide"}

    # Interpolate in flux between the two observations.
    fraction = (f[i] - threshold) / (f[i] - f[j])
    return {**result, "status": "measured",
            "t25_days": day[i] + fraction * gap}


##########
# MAIN FUNCTION
##########


def decline_rate(data_Ia, data_Iax):
    """
    Main decline rate function. Returns a tuple of Pandas DataFrames
    with SNIa and SNIax quarter magnitude time since maximum.
    """

    print("Ia:", data_Ia.shape)
    print("Iax:", data_Iax.shape)

    ia_sample = data_Ia
    iax_sample = data_Iax
    
    ia_z_covered = coverage_sample(ia_sample)
    iax_z_covered = coverage_sample(iax_sample)

    print(f"Ia passing z-band coverage:  {len(ia_z_covered)} / {len(ia_sample)}")
    print(f"Iax passing z-band coverage: {len(iax_z_covered)} / {len(iax_sample)}")

    z_nearest = pd.DataFrame([
        {"object_id": obj["object_id"], "obj_type": obj["obj_type"],
        **nearest_z_observation(obj)}
        for sample in (data_Ia, data_Iax)
        for _, obj in sample.iterrows()
    ])

    z_points = z_nearest.loc[z_nearest["status"] == "measured"].copy()

    near15_z = z_points.loc[z_points["day_after_peak"].between(13, 17)].copy()
    assert not near15_z.duplicated(["obj_type", "object_id"]).any()


    # measure the quarter time
    rows = []
    for sn_type, data in [("SNIa", data_Ia), ("SNIax", data_Iax)]:
        for _, obj in data.iterrows():
            rows.append({"obj_type": sn_type, "object_id": obj["object_id"],
                        **measure_quarter_time(obj)})

    quarter = pd.DataFrame(rows)

    # Select objects with measurable decline times
    measured = quarter.filter(
        cond=quarter["status"] == "measured"
    ).copy()

    ia = measured.loc[
        measured["obj_type"] == "SNIa", ["object_id", "t25_days"]
    ].dropna().copy()

    iax = measured.loc[
        measured["obj_type"] == "SNIax", ["object_id", "t25_days"]
    ].dropna().copy()

    return ia, iax


if __name__ == "__main__":

    import pickle

    with open("data/Ia_z0.2_s0_4000.pkl", "rb") as f:
        ia_data = pickle.load(f)
    with open("data/Iax_z0.2_s0_4000.pkl", "rb") as f:
        iax_data = pickle.load(f)
    
    ia, iax = decline_rate(ia_data, iax_data)

    print("\n", ia)
    print(iax)