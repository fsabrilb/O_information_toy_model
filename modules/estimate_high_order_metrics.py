# -*- coding: utf-8 -*-
"""
Created on Mon March 03 2025

@author: Felipe Abril Bermúdez
"""

# Libraries ----
import warnings
import numpy as np  # type: ignore
import pandas as pd  # type: ignore
import misc_functions as mf
import get_theoretical_model as gtm

from functools import partial

# Import the O-information
from hoi.metrics import Oinfo  # type: ignore

# Global options ----
warnings.filterwarnings("ignore")
pd.options.mode.chained_assignment = None
pd.set_option("display.max_columns", None)


# Estimate O-information from simulated data at a given time ----
def estimate_oinfo_data_at_tau(
    df: pd.DataFrame,
    t0: float,
    params: tuple,
    tau: list = [0]
) -> pd.DataFrame:
    r"""
    Get a DataFrame with O-information (Omega) of the simulated data of the
    noisy triplet interaction with (or without) drift vector. Also, Omega is
    compared with the theoretical value.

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
    params : tuple
        Additional parameters required for the diffusion matrix function. The
        values are described by:
            - $\sigma_{j}$: Strength of the white noise.
            - $\alpha_{i}$: Strength of the polynomial interaction.
            - $\beta_{i}$: Strength of the exponential interaction.
            - $\gamma_{i}$: Strength of the logarithmic interaction.
            - $k_{i}$: Amplitude of the temporal strength.
    tau : list or float
        Filtered time over simulated data.

    Returns:
    --------
    df_final : pd.DataFrame
        DataFrame with the O-information value:
            - time: Time of the simulated data filtered at tau.
            - omega: O-information of the simulated data estimated with the HoI
            library.
            - omega_t: Theoretical O-information of the noisy triplet
            interaction without drift for the given sequence (marginal or joint
            distribution).
    """

    # Set up tau as list
    if isinstance(tau, float):
        tau = [tau]
    tau = tau[0]

    # Generate data for estimate O-information of triplet interaction
    data_ = np.column_stack((
        df[df["time"] == tau]["z_0"].values,
        df[df["time"] == tau]["z_1"].values,
        df[df["time"] == tau]["z_2"].values
    ))

    # Define O-information model from HoI library classes
    model_ = Oinfo(data_, verbose=0)

    # Compute HoI metric using the Gaussian Copula entropy
    hoi_value = model_.fit(minsize=3, maxsize=3, method="gc")

    # Estimate theoretical O-information
    omega_t = gtm.estimate_oinfo(t=tau, t0=t0, params=params)

    # Define final data
    df_final = pd.DataFrame({
        "time": [tau],
        "omega": hoi_value[0],
        "omega_t": [omega_t]
    })

    return df_final


# Estimate O-information from simulated data for all times ----
def estimate_oinfo_data(
    df: pd.DataFrame,
    times: list,
    t0: float,
    params: tuple,
    tqdm_bar: bool = True
) -> pd.DataFrame:
    r"""
    Get a DataFrame with O-information (Omega) of the simulated data of the
    noisy triplet interaction with (or without) drift vector. Also, Omega is
    compared with the theoretical value.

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
    params : tuple
        Additional parameters required for the diffusion matrix function. The
        values are described by:
            - $\sigma_{j}$: Strength of the white noise.
            - $\alpha_{i}$: Strength of the polynomial interaction.
            - $\beta_{i}$: Strength of the exponential interaction.
            - $\gamma_{i}$: Strength of the logarithmic interaction.
            - $k_{i}$: Amplitude of the temporal strength.
    tqdm_bar : bool
        Progress bar in parallel run (default value is True).

    Returns:
    --------
    df_final : pd.DataFrame
        DataFrame with the O-information value:
            - time: Time of the simulated data filtered at tau.
            - omega: O-information of the simulated data estimated with HoI
            library.
            - omega_t: Theoretical O-information of the noisy triplet
            interaction without drift for the given sequence (marginal or joint
            distribution).
    """

    # Auxiliary function for O-information of simulated data at a given time
    fun_local = partial(
        estimate_oinfo_data_at_tau,
        df,
        t0,
        params
    )

    # Parallel loop for binning at different times
    df_final = mf.parallel_run(
        fun=fun_local,
        arg_list=times,
        tqdm_bar=tqdm_bar
    )
    df_final = pd.concat(df_final)

    return df_final
