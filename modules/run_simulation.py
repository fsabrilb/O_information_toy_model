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

# Global options ----
warnings.filterwarnings("ignore")
pd.options.mode.chained_assignment = None
pd.set_option("display.max_columns", None)


# Simulate an O-information toy model path ----
def simulate_toy_model_sample(
    mu_params: tuple,
    drift_params: tuple,
    sigma_params: tuple,
    noise_params: tuple,
    log_path: str,
    log_filename: str,
    verbose: int,
    gidp_args_list: list
):
    r"""
    Estimation of an O-information toy model (TM) sample defined by the
    following stochastic differential equations

    .. math::

        dz_{1}(t) &= \mu_{1}(t)dt+\sigma_{1}dW_{1}(t)+m(z_{1},z_{2},z_{3})dt,\\
        dz_{2}(t) &= \mu_{2}(t)dt + \sigma_{2}dW_{2}(t) + f_{2}(t)dW_{1}(t), \\
        dz_{3}(t) &= \mu_{3}(t)dt + \sigma_{3}dW_{3}(t) + f_{3}(t)dW_{1}(t)

    where $\boldsymbol{W}(t)=\left(W_{1}(t), W_{2}(t), W_{3}(t) \right)$ are
    three independent Wiener process, $f_{2}(t)$ and $f_{3}(t)$ represent the
    temporal strengths between $z_{1}(t)$ and $z_{2}(t)$, and $z_{1}(t)$ and
    $z_{3}(t)$, respectively. Also, we have the evolution parameters given by:
        x0           = gidp_args_list[0]
        t0           = gidp_args_list[1]
        tf           = gidp_args_list[2]
        n_steps      = gidp_args_list[3]
        n_simulation = gidp_args_list[4]

    Parameters:
    ---------------------------------------------------------------------------
    mu_params : tuple
        Additional parameters required for the constant drift over Brownian
        motions. The values are described by:
            - $\mu_{j}$: Drift of the Brownian motion.
    drift_params : tuple
        List of stochastic drift vector function parameters (m_1, m_2, m_3).
    sigma_params : tuple
        List of difussion matrix function parameters (sigma_1, sigma_2,
        sigma_3, a_1, b_1, c_1, k_1, a_2, b_2, c_2, k_2).
    noise_params : tuple
        List of noise vector type parameters, i.e., mean and variance of the
        white noise vector.
    log_path : string
        Local path for logs (default value is "../logs").
    log_filename : string
        Local filename for logs (default value is "log_tm").
    verbose : int
        Provides additional details as to what the computer is doing when
        sample of the TM is running.
    x0 : np.ndarray
        Initial condition of the TM path.
    t0 : float
        Initial time for the TM path.
    tf : float
        Last time for the TM path.
    n_steps : int
        Number of temporal steps used in the simulation of the TM path.
    n_simulation : int
        Number of simulation given to the TM path.

    Returns:
    ---------------------------------------------------------------------------
    df_gidp : pd.DataFrame
        Toy model path information
    """

    # Definition of drift parameters (Brownian motion)
    mu1 = mu_params[0]
    mu2 = mu_params[1]
    mu3 = mu_params[2]
    mu = np.array([mu1, mu2, mu3])

    # Definition of the toy model parameters
    x0 = gidp_args_list[0]  # Initial value
    t0 = gidp_args_list[1]  # Initial time
    tf = gidp_args_list[2]  # Final time
    n_steps = gidp_args_list[3]  # Number of steps
    n_simulation = gidp_args_list[4]  # Simulation label (ID)

    # Another toy model parameters
    n_dim = 3  # System dimensionality
    n_steps = int(n_steps)  # Number of steps
    n_simulation = int(n_simulation)  # Simulation label (ID)

    # Define the initial condition and time interval elapsed
    t = np.linspace(start=t0, stop=tf, num=n_steps)
    z = np.zeros((n_steps, n_dim))
    z[0, :] = x0

    # Parameters for integration of Stochastic differential equation
    dt = (tf - t0) / n_steps  # Temporal step
    dW = np.random.normal(
        loc=noise_params[0],
        scale=noise_params[1]*np.sqrt(dt),
        size=(n_steps, n_dim)
    )  # Noise

    # Integration of stochastic differential equation
    for j in range(0, n_steps - 1):
        # Local update of drift vector and diffusion matrix
        drift = gtm.estimate_drift_vector(z=z[j, :], params=drift_params)
        sigma = gtm.estimate_diffusion_matrix(t=j*dt, params=sigma_params)

        # Update GIDP value
        z[j + 1, :] = z[j, :] + (mu + drift) * dt + np.matmul(sigma, dW[j, :])

    # Definition of final dataframe
    df_gidp = pd.DataFrame({
        "simulation": np.repeat(n_simulation, n_steps),
        "time": t
    })
    for k in range(0, n_dim):
        df_gidp["z_{}".format(k)] = z[:, k]

    # Function development
    if verbose >= 1:
        # Noise type
        process = "Toy Model"

        # Log file
        with open("{}/{}.txt".format(log_path, log_filename), "a") as file:
            file.write(
                "{}: x0={}, t0={}, tf={}, n_s={}, sim={}\n".format(
                    process,
                    x0,
                    t0,
                    tf,
                    n_steps,
                    n_simulation
                )
            )

    return df_gidp


# Simulation of multiple toy model (TM) paths ----
def simulate_toy_model(
    mu_params: tuple,
    drift_params: tuple,
    sigma_params: tuple,
    noise_params: tuple,
    gidp_args_list: list,
    log_path: str = "../logs",
    log_filename: str = "log_tm",
    verbose: int = 1,
    tqdm_bar: bool = True
):
    r"""
    Estimation of multiple O-information toy model (TM) paths defined by the
    following stochastic differential equations

    .. math::

        dz_{1}(t) &= \mu_{1}(t)dt+\sigma_{1}dW_{1}(t)+m(z_{1},z_{2},z_{3})dt,\\
        dz_{2}(t) &= \mu_{2}(t)dt + \sigma_{2}dW_{2}(t) + f_{2}(t)dW_{1}(t), \\
        dz_{3}(t) &= \mu_{3}(t)dt + \sigma_{3}dW_{3}(t) + f_{3}(t)dW_{1}(t)

    where $\boldsymbol{W}(t)=\left(W_{1}(t), W_{2}(t), W_{3}(t) \right)$ are
    three independent Wiener process, $f_{2}(t)$ and $f_{3}(t)$ represent the
    temporal strengths between $z_{1}(t)$ and $z_{2}(t)$, and $z_{1}(t)$ and
    $z_{3}(t)$, respectively. Also, we have the evolution parameters given by:
        x0           = gidp_args_list[k, 0]
        t0           = gidp_args_list[k, 1]
        tf           = gidp_args_list[k, 2]
        n_steps      = gidp_args_list[k, 3]
        n_simulation = gidp_args_list[k, 4]
    for k in {1, 2,..., n_samples}

    Parameters:
    ---------------------------------------------------------------------------
    mu_params : tuple
        Additional parameters required for the constant drift over Brownian
        motions. The values are described by:
            - $\mu_{j}$: Drift of the Brownian motion.
    drift_params : tuple
        List of stochastic drift vector function parameters (m_1, m_2, m_3).
    sigma_params : tuple
        List of difussion matrix function parameters (sigma_1, sigma_2,
        sigma_3, a_1, b_1, c_1, k_1, a_2, b_2, c_2, k_2).
    noise_params : tuple
        List of noise vector type parameters, i.e., mean and variance of the
        white noise vector.
    x0 : np.ndarray
        Initial condition of the TM path.
    t0 : float
        Initial time for the TM path.
    tf : float
        Last time for the TM path.
    n_steps : int
        Number of temporal steps used in the simulation of the TM path.
    n_samples : int
        Number of simulations for the TM paths.
    log_path : string
        Local path for logs (default value is "../logs").
    log_filename : string
        Local filename for logs (default value is "log_tm").
    verbose : int
        Provides additional details as to what the computer is doing when
        sample of the TM is running (default value is 1).
    tqdm_bar : bool
        Progress bar in parallel run (default value is True).

    Returns:
    ---------------------------------------------------------------------------
    df_gidp : pd.DataFrame
        Toy model paths
    """

    # Auxiliary function for simulations of the GIDP
    fun_local = partial(
        simulate_toy_model_sample,
        mu_params,
        drift_params,
        sigma_params,
        noise_params,
        log_path,
        log_filename,
        verbose
    )

    # Parallel loop for simulations of the Toy model paths
    df_gidp = mf.parallel_run(
        fun=fun_local,
        arg_list=gidp_args_list,
        tqdm_bar=tqdm_bar
    )
    df_gidp = pd.concat(df_gidp)

    return df_gidp
