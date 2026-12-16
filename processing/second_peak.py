"""
AST424 PROJECT - SECOND PEAK DETECTION ALGORITHMS

This script contains all the methods to detect a potential
second peak in a supernova's lightcurve. 
The entirety of this code was developed by Yibo in part with 
ChatGPT as a Python notebook, converted manually to a Python 
script by Luna. 
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline
from scipy.signal import find_peaks
from IPython.display import display

from filters import *


##########
# HELPER FUNCTIONS
##########


def clean_lightcurve(lc):

    lc = lc.copy()

    lc = lc[
        (lc["time"] > 0) &
        np.isfinite(lc["time"]) &
        np.isfinite(lc["flux"]) &
        np.isfinite(lc["flux_err"]) &
        (lc["flux_err"] > 0)
    ]

    return lc.sort_values("time")


def coverage_passes(obj):
    lc = clean_lightcurve(obj["lightcurve"])
    lc = lc.loc[lc["band"] == BAND].sort_values("time")

    if len(lc) < 5:
        return False

    z = float(obj["redshift"])

    if not np.isfinite(z) or z < 0:
        return False

    time = lc["time"].to_numpy(dtype=float)
    flux = lc["flux"].to_numpy(dtype=float)
    error = lc["flux_err"].to_numpy(dtype=float)

    primary = np.argmax(flux)

    if flux[primary] / error[primary] < MIN_PRIMARY_SNR:
        return False

    phase = (time - time[primary]) / (1 + z)
    sufficient_snr = flux / error >= MIN_SECONDARY_SNR

    # At least one suitable observation in each interval:
    # [5, 15), [15, 30), [30, 45]
    early = (phase >= 5) & (phase < 15)
    middle = (phase >= 15) & (phase < 30)
    late = (phase >= 30) & (phase <= 45)

    return (
    sum([
        np.any(early & sufficient_snr),
        np.any(middle & sufficient_snr),
        np.any(late & sufficient_snr)
    ]) >= 2
)

##########
# METHOD 1: OBSERVED POINT
##########


def detect_secondary_peaks(obj, band=None):

    if band is None:
        band = BAND

    stages = [
        "total",
        "enough_data",
        "primary_snr",
        "peak_in_window",
        "gap_check",
        "secondary_snr",
        "rise_check",
        "fall_check"
    ]

    passed = {stage: False for stage in stages}
    passed["total"] = True

    lc = clean_lightcurve(obj["lightcurve"])
    lc = lc[lc["band"] == band].copy()

    z = obj["redshift"]


    passed["enough_data"] = True

    time_values = lc["time"].to_numpy()
    flux = lc["flux"].to_numpy()
    flux_err = lc["flux_err"].to_numpy()

    snr = flux / flux_err

    primary = np.argmax(flux)

    if snr[primary] < MIN_PRIMARY_SNR:
        return {"passed": passed, "candidates": []}

    passed["primary_snr"] = True

    peak_time = time_values[primary]

    # Rest-frame days relative to observed maximum
    rest_time = (time_values - peak_time) / (1 + z)

    peaks, _ = find_peaks(flux)

    candidates = []

    for p in peaks:

        if p <= primary:
            continue

        if not MIN_DAYS <= rest_time[p] <= MAX_DAYS:
            continue

        passed["peak_in_window"] = True

        # Check gaps on either side
        gap_before = rest_time[p] - rest_time[p-1]
        gap_after = rest_time[p+1] - rest_time[p]

        if gap_before > MAX_GAP or gap_after > MAX_GAP:
            continue

        passed["gap_check"] = True

        if snr[p] < MIN_SECONDARY_SNR:
            continue

        passed["secondary_snr"] = True

        # Find preceding minimum
        previous = np.where(
            (rest_time < rest_time[p]) &
            (rest_time >= rest_time[p] - MINIMUM_WINDOW)
        )[0]

        if len(previous) == 0:
            continue

        minimum = previous[np.argmin(flux[previous])]

        # Overall rise significance
        rise = flux[p] - flux[minimum]

        rise_err = np.sqrt(
            flux_err[p]**2 + flux_err[minimum]**2
        )

        rise_sigma = rise / rise_err

        if rise_sigma < MIN_RISE_SIGMA:
            continue

        passed["rise_check"] = True

        # Decline significance
        fall = flux[p] - flux[p+1]

        fall_err = np.sqrt(
            flux_err[p]**2 + flux_err[p+1]**2
        )

        fall_sigma = fall / fall_err

        if fall_sigma < MIN_FALL_SIGMA:
            continue

        passed["fall_check"] = True

        candidates.append({
            "secondary_time": time_values[p],
            "days_after_peak": rest_time[p],
            "secondary_flux": flux[p],
            "secondary_snr": snr[p],
            "rise_sigma": rise_sigma,
            "fall_sigma": fall_sigma,
            "peak_index": p
        })

    return {
        "object_id": obj["object_id"],
        "obj_type": obj["obj_type"],
        "redshift": z,
        "band": band,
        "primary_time": peak_time,
        "primary_index": primary,
        "lightcurve": lc,
        "candidates": candidates,
        "passed": passed
    }


##########
# METHOD 2: SECOND ORDER SPLINE
##########


def quadratic_gap15(
    obj,
    rise_threshold=1.0,
    fall_threshold=1.0,
    anchor_window=5.0,
    smoothing_factor=1.0,
):
    """
    Spline locates the feature; actual observations validate it.
    anchor_window is an exploratory matching tolerance in rest-frame days.
    """
    lc = clean_lightcurve(obj["lightcurve"])
    lc = lc[lc["band"] == BAND].copy()
    z = obj["redshift"]

    if lc.empty or not np.isfinite(z) or z < 0:
        return np.nan, "invalid_data", []

    # Merge duplicate times, assuming independent errors.
    lc["w"] = 1 / lc["flux_err"]**2
    lc["wf"] = lc["w"] * lc["flux"]

    grouped = lc.groupby("time", sort=True).agg(
        w=("w", "sum"), wf=("wf", "sum")
    )

    t = grouped.index.to_numpy(dtype=float)
    flux = (grouped["wf"] / grouped["w"]).to_numpy()
    error = np.sqrt(1 / grouped["w"]).to_numpy()

    primary = np.argmax(flux)
    if flux[primary] / error[primary] < MIN_PRIMARY_SNR:
        return np.nan, "low_primary_snr", []

    phase = (t - t[primary]) / (1 + z)
    keep = (phase >= -20) & (phase <= 60)
    x, y, sigma = phase[keep], flux[keep], error[keep]

    if len(x) < 5:
        return np.nan, "too_few_times", []

    grid = np.linspace(x.min(), x.max(), 2000)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)

            spline = UnivariateSpline(
                x, y, w=1 / sigma, k=2,
                s=smoothing_factor * len(x), ext=2,
            )
            fitted = spline(grid)

        if not np.all(np.isfinite(fitted)):
            return np.nan, "nonfinite_fit", []

    except (ValueError, RuntimeError, UserWarning):
        return np.nan, "fit_failed", []

    maxima, _ = find_peaks(fitted)
    minima, _ = find_peaks(-fitted)
    diagnostics = []

    for peak in maxima:
        peak_day = grid[peak]

        if not MIN_DAYS <= peak_day <= MAX_DAYS:
            continue

        preceding = minima[
            (grid[minima] > 0)
            & (grid[minima] < peak_day)
            & (grid[minima] >= peak_day - MINIMUM_WINDOW)
        ]

        if len(preceding) == 0:
            diagnostics.append(dict(peak_day=peak_day, accepted=False, reason="no_preceding_trough"))
            continue

        trough = preceding[-1]
        trough_day = grid[trough]

        # Preserve the previous basic sampling check.
        left = np.flatnonzero(x <= trough_day)
        right = np.flatnonzero(x > peak_day)

        if len(left) == 0 or len(right) == 0:
            diagnostics.append(dict(peak_day=peak_day, accepted=False, reason="missing_bracket"))
            continue

        segment = x[left[-1]:right[0] + 1]
        rise_points = np.sum((x > trough_day) & (x <= peak_day))
        fall_points = np.sum(
            (x > peak_day) & (x <= peak_day + MAX_GAP)
        )

        if not (
            np.all(np.diff(segment) <= MAX_GAP)
            and rise_points >= 1
            and fall_points >= 1
        ):
            diagnostics.append(dict(peak_day=peak_day, accepted=False, reason="gap_or_sampling"))
            continue

        # Select anchors by TIME proximity, not by extreme flux.
        peak_options = np.flatnonzero(
            (np.abs(x - peak_day) <= anchor_window)
            & (x > trough_day)
        )
        if len(peak_options) == 0:
            diagnostics.append(dict(peak_day=peak_day, accepted=False, reason="no_peak_anchor"))
            continue

        p = peak_options[
            np.argmin(np.abs(x[peak_options] - peak_day))
        ]

        trough_options = np.flatnonzero(
            (np.abs(x - trough_day) <= anchor_window)
            & (x > 0)
            & (x < x[p])
        )
        if len(trough_options) == 0:
            diagnostics.append(dict(peak_day=peak_day, accepted=False, reason="no_trough_anchor"))
            continue

        v = trough_options[
            np.argmin(np.abs(x[trough_options] - trough_day))
        ]

        # First observation after both the fitted peak and peak anchor.
        fall_options = np.flatnonzero(
            (x > max(peak_day, x[p]))
            & (x <= peak_day + MAX_GAP)
        )
        if len(fall_options) == 0:
            diagnostics.append(dict(peak_day=peak_day, accepted=False, reason="no_fall_anchor"))
            continue

        q = fall_options[0]

        rise_sigma = (
            (y[p] - y[v])
            / np.sqrt(sigma[p]**2 + sigma[v]**2)
        )
        fall_sigma = (
            (y[p] - y[q])
            / np.sqrt(sigma[p]**2 + sigma[q]**2)
        )
        peak_snr = y[p] / sigma[p]

        accepted = (
            peak_snr >= MIN_SECONDARY_SNR
            and rise_sigma >= rise_threshold
            and fall_sigma >= fall_threshold
        )

        diagnostics.append({
            "peak_day": peak_day,
            "trough_day": trough_day,
            "fitted_amplitude": fitted[peak] - fitted[trough],
            "observed_rise": y[p] - y[v],
            "rise_sigma": rise_sigma,
            "fall_sigma": fall_sigma,
            "peak_snr": peak_snr,
            "accepted": bool(accepted),
            "reason": "accepted" if accepted else ", ".join(
                name for name, failed in [("peak_snr", peak_snr < MIN_SECONDARY_SNR),
                ("rise", rise_sigma < rise_threshold), ("fall", fall_sigma < fall_threshold)] if failed),
            "rise_anchor_day": x[v], "peak_anchor_day": x[p], "fall_anchor_day": x[q],
        })

    detected = any(d["accepted"] for d in diagnostics)

    return (
        int(detected),
        "candidate_detected" if detected else "no_qualifying_candidate",
        diagnostics,
    )


##########
# MAIN FUNCTION
##########


def second_peak(ia_data, iax_data):
    """
    Main function. Returns a 2uple of Pandas DataFrames of object_id, type, 
    spline_detected, with the two SN types separated.
    """
    samples = [ia_data, iax_data]
    objects = pd.concat(samples, ignore_index=True)
    objects["object_id"] = objects["object_id"].astype(str)
    objects = objects.set_index("object_id", drop=False, verify_integrity=True)

    rows, events = [], []
    for i, (oid, obj) in enumerate(objects.iterrows(), start=1):
        key = {"object_id": oid, "obj_type": obj["obj_type"]}
        ok = coverage_passes(obj)
        obs, quad, status = np.nan, np.nan, "coverage_failed"
        if ok:
            peaks = detect_secondary_peaks(obj)["candidates"]
            obs = int(bool(peaks))
            quad, status, details = quadratic_gap15(obj)
            for p in peaks:
                events.append(dict(**key, method="observed", accepted=True, reason="accepted", **p))
            for d in details:
                events.append(dict(**key, method="quadratic", **d))
            if not details and status == "no_qualifying_candidate":
                events.append(dict(**key, method="quadratic", accepted=False, reason="no_fitted_peak_in_window"))
            rows.append(dict(**key, spline_detected=quad))
        
        if i % 2000 == 0:
            print(f"{i}/{len(objects)}")
    
    results = pd.DataFrame(rows)
    details = pd.DataFrame(events) if events else pd.DataFrame(columns=["object_id","obj_type","method","accepted","reason"])
    results = results.dropna(subset=["spline_detected"]).astype(dtype= {"object_id":"str",
                                                                "obj_type":"str","spline_detected":"int64"})

    return (results.filter(cond=results["obj_type"] == "SNIa"), 
            results.filter(cond=results["obj_type"] == "SNIax"))


if __name__ == "__main__":
    
    import pickle

    with open("data/Ia_z0.2_s0_4000.pkl", "rb") as f:
        ia_data = pickle.load(f)
    with open("data/Iax_z0.2_s0_4000.pkl", "rb") as f:
        iax_data = pickle.load(f)
    
    second_peak(ia_data, iax_data)