# -*- coding: utf-8 -*-
"""
Created on Mon March 03 2025

@author: Felipe Abril Bermúdez
"""

# Libraries ----
import warnings
import itertools
import numpy as np  # type: ignore
import pandas as pd  # type: ignore
import misc_functions as mf
import get_theoretical_model as gtm

from functools import partial

# Global options ----
warnings.filterwarnings("ignore")
pd.options.mode.chained_assignment = None
pd.set_option('display.max_columns', None)


# Binning of the simulated data at a given time tau ----
def bin_data_at_tau(
    df: pd.DataFrame,
    t0: float,
    z0: np.ndarray,
    params: tuple,
    bins_dict: dict = None,
    tau: list = [0]
) -> pd.DataFrame:
    r"""
    Get a DataFrame with histogram data and bin midpoints for combinations of
    $z_{0}$, $z_{1}$, $z_{2}$, where $z$ represents the noisy triplet
    interaction with (or without) drift vector. Also, the frequencies are
    compared with the theoretical probability density function without drift.

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with the simulated data with columns:
            - simulation: ID of the simulation.
            - time: Time of the simulated data (equally distributed).
            - z_0: First component of the noisy triplet interaction.
            - z_1: Second component of the noisy triplet interaction.
            - z_2: Third component of the noisy triplet interaction.
    t0 : float
        The lower limit of integration (starting time).
    z0 : np.ndarray
        Initial condition of the toy model (noisy triplet interaction) path.
    params : tuple
        Additional parameters required for the diffusion matrix function. The
        values are described by:
            - $a_{i}$: Strength of the polynomial interaction.
            - $b_{i}$: Strength of the exponential interaction.
            - $c_{i}$: Strength of the logarithmic interaction.
            - $k_{i}$: Amplitude of the temporal strength.
    bins_dict : dict
        Dictionary for the number of the bins per variable. For instance,
        {'z0': 20, 'z1': 30, 'z2': 25}.
    tau : list or float
        Filtered time over simulated data.

    Returns:
    --------
    df_final : pd.DataFrame
        DataFrame with the midpoints values over each binned group and columns:
            - time: Time of the simulated data filtered at tau.
            - z_0: First component of the noisy triplet interaction.
            - z_1: Second component of the noisy triplet interaction.
            - z_2: Third component of the noisy triplet interaction.
            - psi: Normalized frequency (density) of the given combination of
            z_0, z_1, z_2 in an interval $(z_{j} - dz_{j}, z_{j} + dz_{j})$
            with $dz_{j}=\frac{range(z_{j})}{2 bins(z_{j})}$, for all
            $j\in\{0, 1, 2\}$.
            - psi_t: Theoretical probability density function of the noisy
            triplet interaction without drift for the given sequence (marginal
            or joint distribution).
    """

    # Set up tau as list
    if isinstance(tau, float):
        tau = [tau]
    tau = tau[0]

    # Binning parametrization
    df_filtered = df[df["time"] == tau]
    z0_ = df_filtered["z_0"].values
    z1_ = df_filtered["z_1"].values
    z2_ = df_filtered["z_2"].values
    bins_dict = bins_dict or {}

    # Auxiliary function for the binning per variable (Default: 20 bins)
    def get_bins(key):
        return bins_dict.get(key, 20)

    rows = []

    # Univariate distributions (Marginal distributions)
    range_1d = enumerate(zip(["z0", "z1", "z2"], [z0_, z1_, z2_]), start=1)
    for i, (label, z) in range_1d:
        hist, edges = np.histogram(z, bins=get_bins(label), density=True)
        mids = 0.5 * (edges[1:] + edges[:-1])
        for mid, psi in zip(mids, hist):
            row = {
                "time": tau,
                "seq": str(i),
                "midpoint_0": mid if i == 1 else np.nan,
                "midpoint_1": mid if i == 2 else np.nan,
                "midpoint_2": mid if i == 3 else np.nan,
                "psi": psi
            }
            rows.append(row)

    # Bivariate distributions (Marginal distributions)
    range_2d = [
        ("12", z0_, z1_, (0, 1)),
        ("13", z0_, z2_, (0, 2)),
        ("23", z1_, z2_, (1, 2))
    ]
    for (label, zi, zj, idx) in range_2d:
        key_i = "z{}".format(idx[0])
        key_j = "z{}".format(idx[1])
        bins = [get_bins(key_i), get_bins(key_j)]
        hist, xi, yi = np.histogram2d(zi, zj, bins=bins, density=True)
        xmid = 0.5 * (xi[1:] + xi[:-1])
        ymid = 0.5 * (yi[1:] + yi[:-1])
        for ix, iy in itertools.product(range(len(xmid)), range(len(ymid))):
            row = {
                "time": tau,
                "seq": label,
                "midpoint_0": xmid[ix] if idx[0] == 0 else (ymid[iy] if idx[1] == 0 else np.nan),  # noqa: 501
                "midpoint_1": xmid[ix] if idx[0] == 1 else (ymid[iy] if idx[1] == 1 else np.nan),  # noqa: 501
                "midpoint_2": xmid[ix] if idx[0] == 2 else (ymid[iy] if idx[1] == 2 else np.nan),  # noqa: 501
                "psi": hist[ix, iy]
            }
            rows.append(row)

    # Trivariate distribution (Joint distribution)
    data = np.stack([z0_, z1_, z2_], axis=1)
    bins = [get_bins("z0"), get_bins("z1"), get_bins("z2")]
    hist, edges = np.histogramdd(data, bins=bins, density=True)
    mids = [0.5 * (e[1:] + e[:-1]) for e in edges]
    for ix, iy, iz in itertools.product(range(len(mids[0])), range(len(mids[1])), range(len(mids[2]))):  # noqa: 501
        row = {
            "time": tau,
            "seq": "123",
            "midpoint_0": mids[0][ix],
            "midpoint_1": mids[1][iy],
            "midpoint_2": mids[2][iz],
            "psi": hist[ix, iy, iz]
        }
        rows.append(row)

    df_bin = pd.DataFrame(rows)

    # Estimation of theoretical probability density function (PDF)
    df_final = []
    for seq in df_bin["seq"].unique():
        df_seq = df_bin[df_bin["seq"] == seq]

        # Filling z values vector (swapping sequences 0 <-> 1)
        z = np.zeros((len(df_seq), 3))
        if seq == "1":
            z[:, 2] = df_seq["midpoint_0"].values
            seq_ = "3"
        elif seq == "2":
            z[:, 1] = df_seq["midpoint_1"].values
            seq_ = "2"
        elif seq == "3":
            z[:, 0] = df_seq["midpoint_2"].values
            seq_ = "1"
        elif seq == "12":
            z[:, 2] = df_seq["midpoint_0"].values
            z[:, 1] = df_seq["midpoint_1"].values
            seq_ = "23"
        elif seq == "13":
            z[:, 2] = df_seq["midpoint_0"].values
            z[:, 0] = df_seq["midpoint_2"].values
            seq_ = "13"
        elif seq == "23":
            z[:, 1] = df_seq["midpoint_1"].values
            z[:, 0] = df_seq["midpoint_2"].values
            seq_ = "12"
        elif seq == "123":
            z[:, 2] = df_seq["midpoint_0"].values
            z[:, 1] = df_seq["midpoint_1"].values
            z[:, 0] = df_seq["midpoint_2"].values
            seq_ = seq
        else:
            raise ValueError("Unknown sequence: {}".format(seq))

        # Estimation of the joint and marginal theoretical PDF (non-drift case)
        df_seq["psi_t"] = gtm.estimate_marginal_pdf_toy_model(
            t=tau,
            t0=t0,
            z=z,
            z0=z0,
            params=params,
            sequence=seq_
        )
        df_final.append(df_seq)

    df_final = pd.concat(df_final, ignore_index=True).fillna(0)

    return df_final


# Binning of the simulated data for all times ----
def bin_simulated_data(
    df: pd.DataFrame,
    times: list,
    t0: float,
    z0: np.ndarray,
    params: tuple,
    bins_dict: dict = None,
    tqdm_bar: bool = True
) -> pd.DataFrame:
    r"""
    Get a DataFrame with histogram data and bin midpoints for combinations
    of $z_{0}$, $z_{1}$, $z_{2}$, where $z$ represents the noisy triplet
    interaction with (or without) drift vector. Also, the frequencies are
    compared with the theoretical probability density function without drift.

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with the simulated data with columns:
            - simulation: ID of the simulation.
            - time: Time of the simulated data (equally distributed).
            - z_0: First component of the noisy triplet interaction.
            - z_1: Second component of the noisy triplet interaction.
            - z_2: Third component of the noisy triplet interaction.
    times : list
        Times for the estimation of the binned data at a given time.
    t0 : float
        The lower limit of integration (starting time).
    z0 : np.ndarray
        Initial condition of the toy model (noisy triplet interaction) path.
    params : tuple
        Additional parameters required for the diffusion matrix function. The
        values are described by:
            - $a_{i}$: Strength of the polynomial interaction.
            - $b_{i}$: Strength of the exponential interaction.
            - $c_{i}$: Strength of the logarithmic interaction.
            - $k_{i}$: Amplitude of the temporal strength.
    bins_dict : dict
        Dictionary for the number of the bins per variable (equal for all given
        times). For instance, {'z0': 20, 'z1': 30, 'z2': 25}.
    tqdm_bar : bool
        Progress bar in parallel run (default value is True).

    Returns:
    --------
    df_bin : pd.DataFrame
        DataFrame with the midpoints values over each binned group and columns:
            - time: Time of the simulated data.
            - z_0: First component of the noisy triplet interaction.
            - z_1: Second component of the noisy triplet interaction.
            - z_2: Third component of the noisy triplet interaction.
            - psi: Normalized frequency (density) of the given combination of
            z_0, z_1, z_2 in an interval $(z_{j} - dz_{j}, z_{k} + dz_{k})$
            with $dz_{j}=\frac{range(z_{j})}{2 bins(z_{j})}$, for all
            $j\in\{0, 1, 2\}$.
            - psi_t: Theoretical probability density function of the noisy
            triplet interaction without drift for the given sequence (marginal
            or joint distribution).
    """

    # Auxiliary function for binning the simulated data at a given time
    fun_local = partial(
        bin_data_at_tau,
        df,
        t0,
        z0,
        params,
        bins_dict
    )

    # Parallel loop for binning at different times
    df_bin = mf.parallel_run(
        fun=fun_local,
        arg_list=times,
        tqdm_bar=tqdm_bar
    )
    df_bin = pd.concat(df_bin)

    return df_bin


# Estimate mean and covariance matrix of the binned data at a given time ----
def compute_moments_at_tau(
    df_binned: pd.DataFrame,
    t0: float,
    params: tuple,
    p: float = 2,
    tau: list = [0]
) -> pd.DataFrame:
    r"""
    Compute means and second moments (around the origin) of the simulated data
    of the noisy triplet interaction with (or without) drift vector.

    Parameters:
    -----------
    df_binned : pd.DataFrame
        DataFrame with the binned data with columns:
            - time: Time of the simulated data.
            - seq: Determines the combination of marginal distribution to be
            estimated. The following possibilities are available:
                - '1': Marginal of $z_{1}$.
                - '2': Marginal of $z_{2}$.
                - '3': Marginal of $z_{3}$.
                - '12': Marginal of $z_{1}$ and $z_{2}$.
                - '13': Marginal of $z_{1}$ and $z_{3}$.
                - '23': Marginal of $z_{2}$ and $z_{3}$.
                - In other case, computes the joint PDF.
            - midpoint_0: First component of the noisy triplet interaction.
            - midpoint_1: Second component of the noisy triplet interaction.
            - midpoint_2: Third component of the noisy triplet interaction.
            - psi: Normalized frequency (density) of the given combination of
            z_0, z_1, z_2 in an interval $(z_{j} - dz_{j}, z_{j} + dz_{j})$
            with $dz_{j}=\frac{range(z_{j})}{2 bins(z_{j})}$, for all
            $j\in\{0, 1, 2\}$.
            - psi_t: Theoretical probability density function of the noisy
            triplet interaction without drift for the given sequence (marginal
            or joint distribution).
    t0 : float
        The lower limit of integration (starting time).
    params : tuple
        Additional parameters required for the diffusion matrix function. The
        values are described by:
            - $a_{i}$: Strength of the polynomial interaction.
            - $b_{i}$: Strength of the exponential interaction.
            - $c_{i}$: Strength of the logarithmic interaction.
            - $k_{i}$: Amplitude of the temporal strength.
    p : float
        Exponent in the estimation of p-norm.
    tau : list or float
        Filtered time over simulated data.

    Returns:
    --------
    df_ : pd.DataFrame
        DataFrame with the computed means and second moments:
            - time: Time of the simulated data filtered at tau.
            - seq: Determines the combination of marginal distribution to be
            estimated.
            - parameter: Name given to the parameters. For instance,
            ['mean_1', ..., 'mean_i', ..., 'cov_11', ..., 'cov_ij'].
            - value: Expectation value for the respective parameter for psi
            (simulated data).
            - value_t: Expectation value for the respective parameter for psi_t
            (theoretical approach).
    """

    # Set up tau as list
    if isinstance(tau, float) or isinstance(tau, int):
        tau = [tau]
    tau = tau[0]

    # Definition of parameters (diffusion integrals)
    d1 = gtm.estimate_dn(t=tau, t0=t0, n=1, params=params)
    d2 = gtm.estimate_dn(t=tau, t0=t0, n=2, params=params)
    d3 = gtm.estimate_dn(t=tau, t0=t0, n=3, params=params)
    d4 = gtm.estimate_dn(t=tau, t0=t0, n=4, params=params)
    d5 = gtm.estimate_dn(t=tau, t0=t0, n=5, params=params)
    d6 = gtm.estimate_dn(t=tau, t0=t0, n=6, params=params)

    # Define configurations
    configs = {
        "1": ["midpoint_0"],
        "2": ["midpoint_1"],
        "3": ["midpoint_2"],
        "12": ["midpoint_0", "midpoint_1"],
        "13": ["midpoint_0", "midpoint_2"],
        "23": ["midpoint_1", "midpoint_2"],
        "123": ["midpoint_0", "midpoint_1", "midpoint_2"]
    }

    df_filtered = df_binned[df_binned["time"] == tau]
    df_ = []
    for seq, midpoints in configs.items():
        # Moments selection - Coordinates
        d = len(midpoints)
        means_coords = [(m,) for m in midpoints]
        cov_coords = [
            (midpoints[i], midpoints[j]) for i in range(d) for j in range(i, d)
        ]
        coords = means_coords + cov_coords

        # Moments selection - Labels
        param_labels = [f"mean_{i+1}" for i in range(d)] + [
            f"cov_{i+1}{j+1}" for i in range(d) for j in range(i, d)
        ]

        # z values selection (midpoints)
        df_seq = df_filtered[df_filtered["seq"] == seq]
        psi = df_seq["psi"].values
        psi = psi / np.sum(psi)

        # Estimation of moments around the origin (simulated data)
        psi_moments = [np.sum(
            np.prod([df_seq[c] for c in comb], axis=0) * psi
        ) for comb in coords]

        # Estimation of moments around the origin (theoretical approach)
        if seq == "1":
            psi_t_moments = [0, d3]
        elif seq == "2":
            psi_t_moments = [0, d2]
        elif seq == "3":
            psi_t_moments = [0, d1]
        elif seq == "12":
            psi_t_moments = [0, 0, d3, d4, d2]
        elif seq == "13":
            psi_t_moments = [0, 0, d3, d5, d1]
        elif seq == "23":
            psi_t_moments = [0, 0, d2, d6, d1]
        else:
            psi_t_moments = [0, 0, 0, d3, d4, d5, d2, d6, d1]

        # Get whole error (euclidean approach and independent moments)
        norm_value = np.power(np.sum(np.power(psi_moments, p)), 1 / p)
        norm_value_t = np.power(np.sum(np.power(psi_t_moments, p)), 1 / p)

        # Generate final data
        df_out = pd.DataFrame({
            "time": tau,
            "seq": seq,
            "parameter": param_labels,
            "value": psi_moments,
            "value_t": psi_t_moments,
            "norm_value": norm_value,
            "norm_value_t": norm_value_t
        })
        df_.append(df_out)

    df_ = pd.concat(df_, ignore_index=True)

    # Percentage errors (value and norm)
    df_["value_mae"] = np.abs(df_["value_t"] - df_["value"])
    # df_["value_error"] = 100 * df_["value_error"] / df_["value_t"]

    df_["norm_error"] = np.abs(df_["norm_value_t"] - df_["norm_value"])
    df_["norm_error"] = 100 * df_["norm_error"] / df_["norm_value_t"]

    return df_


# Estimate mean and covariance matrix of the binned data for all times ----
def compute_moments(
    df_binned: pd.DataFrame,
    times: list,
    t0: float,
    params: tuple,
    p: float = 2,
    tqdm_bar: bool = True
) -> pd.DataFrame:
    r"""
    Compute means and second moments (around the origin) of the simulated data
    of the noisy triplet interaction with (or without) drift vector.

    Parameters:
    -----------
    df_binned : pd.DataFrame
        DataFrame with the binned data with columns:
            - time: Time of the simulated data.
            - seq: Determines the combination of marginal distribution to be
            estimated. The following possibilities are available:
                - '1': Marginal of $z_{1}$.
                - '2': Marginal of $z_{2}$.
                - '3': Marginal of $z_{3}$.
                - '12': Marginal of $z_{1}$ and $z_{2}$.
                - '13': Marginal of $z_{1}$ and $z_{3}$.
                - '23': Marginal of $z_{2}$ and $z_{3}$.
                - In other case, computes the joint PDF.
            - midpoint_0: First component of the noisy triplet interaction.
            - midpoint_1: Second component of the noisy triplet interaction.
            - midpoint_2: Third component of the noisy triplet interaction.
            - psi: Normalized frequency (density) of the given combination of
            z_0, z_1, z_2 in an interval $(z_{j} - dz_{j}, z_{j} + dz_{j})$
            with $dz_{j}=\frac{range(z_{j})}{2 bins(z_{j})}$, for all
            $j\in\{0, 1, 2\}$.
            - psi_t: Theoretical probability density function of the noisy
            triplet interaction without drift for the given sequence (marginal
            or joint distribution).
    times : list
        Times for the estimation of the binned data at a given time.
    t0 : float
        The lower limit of integration (starting time).
    params : tuple
        Additional parameters required for the diffusion matrix function. The
        values are described by:
            - $a_{i}$: Strength of the polynomial interaction.
            - $b_{i}$: Strength of the exponential interaction.
            - $c_{i}$: Strength of the logarithmic interaction.
            - $k_{i}$: Amplitude of the temporal strength.
    p : float
        Exponent in the estimation of p-norm.
    tqdm_bar : bool
        Progress bar in parallel run (default value is True).

    Returns:
    --------
    df_final : pd.DataFrame
        DataFrame with the computed means and second moments:
            - time: Time of the simulated data filtered at tau.
            - seq: Determines the combination of marginal distribution to be
            estimated.
            - parameter: Name given to the parameters. For instance,
            ['mean_1', ..., 'mean_i', ..., 'cov_11', ..., 'cov_ij'].
            - value: Expectation value for the respective parameter for psi
            (simulated data).
            - value_t: Expectation value for the respective parameter for psi_t
            (theoretical approach).
    """

    # Auxiliary function for estimate moments method at a given time
    fun_local = partial(
        compute_moments_at_tau,
        df_binned,
        t0,
        params,
        p
    )

    # Parallel loop for estimating moments around origin at different times
    df_final = mf.parallel_run(
        fun=fun_local,
        arg_list=times,
        tqdm_bar=tqdm_bar
    )
    df_final = pd.concat(df_final)

    return df_final
