# -*- coding: utf-8 -*-
"""
Created on Mon March 03 2025

@author: Felipe Abril Bermúdez
"""

# Libraries ----
import re
import numpy as np  # type: ignore
import pandas as pd  # type: ignore
from misc_functions import define_sci_notation_latex as dsnl


# Standardize deterministic HoI labels ----
def parse_mdict(lbl: str, tol: float = 1e-12) -> dict:
    r"""
    Extract from a string like 'm1_-0.6_m2_0_m3_0.2' the values of m's. Drops
    any $m_{i}$ term whose value is numerically zero ($|m_i| <= tol$).

    Parameters
    ----------
    lbl : str
        String of the form 'm1_val1_m2_val2_m3_val3'
    tol : float
        Numerical tolerance to treat small values as zero (default 1e-12)

    Returns:
    --------
    out : dict
        Dictionary with $m_{i}$ as key and value as numerical value.
    """
    # Find all m<number>_<value> pairs
    pairs = re.findall(
        r"m(\d+)_([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)",
        lbl
    )
    out = {}
    for i, v in pairs:
        val = float(v)
        if abs(val) <= tol:  # keep only nonzero terms
            continue
        out[f"m{i}"] = val
    return out


# Get first zero crossing over O-information curve ignoring fluctuations ----
def get_first_zero_crossing_and_direction(
    t: np.ndarray,
    y: np.ndarray,
    tol: float = 1e-4
) -> tuple:
    r"""
    Return the linear-interpolated time of the first sign change for an
    arbitrary curve where the vertical change $|y_{k+1} - y_{k}|$ exceeds
    'tol' to avoid underfitting problems. In the case of O-information, a
    positive-negative change gives the redundant-synergy transition, and a
    negative-positive change gives the synergy-redundant transition.

    If none satisfy the condition, return np.nan.

    Parameters
    ----------
    t : np.ndarray
        Independent array of size N.
    y : np.ndarray
        Dependent array $y(t)=(y(t_{k}))=(y_{k})$ of size N.
    tol : float
        Numerical tolerance to treat small values as zero (default 1e-12)

    Returns:
    --------
    t_cross : np.array
        Time of the first zero crossing. If no crossing returns np.nan
    direction : str
        Transition 'redundant-synergy' (positive to negative) or
        'synergy-redundant' (negative to positive). If no crossing returns None
    """

    if len(y) < 2:
        return np.nan, None

    signs = np.sign(y)
    # Treat exact zeros as previous sign
    for k in range(len(signs) - 1):
        dy = y[k + 1] - y[k]
        if abs(dy) < tol:
            # Ignore small oscillations below tolerance
            continue

        # Handle exact zero cases
        if signs[k] == 0 and y[k + 1] != 0:
            return t[k]
        if signs[k + 1] == 0 and y[k] != 0:
            return t[k + 1]

        # Detect proper sign change
        if signs[k] * signs[k + 1] < 0:
            # Linear interpolation for the zero-crossing point
            t0, t1 = t[k], t[k + 1]
            y0, y1 = y[k], y[k + 1]
            if y1 == y0:
                t_cross = t1  # degenerate, no slope
            else:
                alpha = -y0 / (y1 - y0)
                t_cross = t0 + alpha * (t1 - t0)
            direction = "redundant-synergy" if dy < 0 else "synergy-redundant"

            return float(t_cross), direction
    return np.nan, None


# Compute curvature of the curve as sharpness measure ----
def get_second_derivative_abs_peak(t: np.ndarray, y: np.ndarray) -> tuple:
    r"""
    Compute the absolute value of the second derivative for an arbitrary curve
    as a measure of the sharpness of the curve using numpy.gradient with
    nonuniform $t$.

    Parameters
    ----------
    t : np.ndarray
        Independent array of size N.
    y : np.ndarray
        Dependent array $y(t)=(y(t_{k}))=(y_{k})$ of size N.

    Returns:
    --------
    t_peak : float
        Time of the maximum sharpness in the curve. If len(t) < 3 return nan.
    sharpness : float
        Maximum value of the second derivative of the curve. If len(t) < 3
        return nan.
    """

    if len(t) < 3:
        return np.nan, np.nan

    dy_dt = np.gradient(y, t)
    d2y_dt2 = np.gradient(dy_dt, t)
    idx = int(np.nanargmax(np.abs(d2y_dt2)))

    t_peak = float(t[idx])
    sharpness = float(np.abs(d2y_dt2[idx]))

    return t_peak, sharpness


# Summarize measures of O-information behaviour ----
def summarize_oinfo(
    df_oinfo: pd.DataFrame,
    use_theoretical: bool = False,
    tol: float = 1e-4,
    significant_figures: int = 2
) -> pd.DataFrame:
    r"""
    Summarize O-information trajectories by label:
        - First zero crossing time and direction (transition type)
        - Minimum O-info and its time
        - Late-time O-info level
        - Sharpness of the O-information approximated with the second
        derivative.

    Parameters
    ----------
    df_oinfo : pd.DataFrame
        Pandas dataframe with the O-information values with columns:
            - label: A string with the $m_{i}$ values.
            - time: Computational time.
            - omega: O-information value at a given time.
            - omega_t: O-information of noisy triplet interaction at a given
            time.
    use_theoretical : bool
        Uses of the column 'omega' or 'omega_t' for the analysis.
    tol : float
        Numerical tolerance to treat small values as zero (default 1e-12)
    significant_figures : int
        Number of significant figures in number (default value 2)

    Returns:
    --------
    pd.DataFrame
        Summary of the previous measures for each label in the df_oinfo
        dataframe.
    """
    ycol = "omega_t" if use_theoretical else "omega"
    out = []

    for lbl, g in df_oinfo.groupby("label"):
        gg = g[g["time"] > 0].sort_values("time")
        t = gg["time"].to_numpy()
        y = gg[ycol].to_numpy()

        # First zero crossing and direction
        t_cross, dir_cross = get_first_zero_crossing_and_direction(t, y, tol)

        # Minimum value and time
        i_min = int(np.nanargmin(y))
        t_min, omega_min = float(t[i_min]), float(y[i_min])

        # Late-time value
        t_late, omega_late = float(t[-1]), float(y[-1])

        # Sharpness
        t_sharp, sharp_max = get_second_derivative_abs_peak(t, y)

        mvals = parse_mdict(lbl)
        t_cross = np.round(t_cross, significant_figures)
        t_min = np.round(t_min, significant_figures)
        t_late = np.round(t_late, significant_figures)
        t_sharp = np.round(t_sharp, significant_figures)

        omega_min = dsnl(omega_min, significant_figures)
        omega_late = dsnl(omega_late, significant_figures)
        sharp_max = dsnl(sharp_max, significant_figures)

        out.append({
            "label": lbl,
            "m1": mvals.get("m1", np.nan),
            "m2": mvals.get("m2", np.nan),
            "m3": mvals.get("m3", np.nan),
            "t_cross": t_cross,
            "transition": dir_cross,
            "t_min": t_min,
            "omega_min": omega_min,
            "t_late": t_late,
            "omega_late": omega_late,
            "t_sharpness": t_sharp,
            "sharpness": sharp_max
        })

    return pd.DataFrame(out).sort_values(["m1", "m2", "m3", "label"])
