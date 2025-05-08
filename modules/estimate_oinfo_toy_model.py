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

from functools import partial
from scipy.integrate import quad  # type: ignore

# Import the O-information
from hoi.metrics import Oinfo  # type: ignore

# Global options ----
warnings.filterwarnings("ignore")
pd.options.mode.chained_assignment = None
pd.set_option('display.max_columns', None)


# Define temporal strength ----
def estimate_temporal_strength(
    t: np.ndarray,
    a: float,
    b: float,
    c: float
) -> np.ndarray:
    r"""
    Compute the temporal strength of the correlated noises in the O-information
    toy model as:

    .. math::

        f(t) &= t^{a}e^{-bt}\ln^{c}{(t)}

    with $a\geq0$, $b\geq0$, and $c\geq0$.

    Parameters:
    -----------
    t : np.ndarray
        Current time.
    params : tuple
        Additional parameters required for the temporal strength function. The
        values are described by:
            - $a$: Strength of the polynomial interaction.
            - $b$: Strength of the exponential interaction.
            - $c$: Strength of the logarithmic interaction.

    Returns:
    --------
    z : np.ndarray
        The computed temporal strength.
    """

    if t == 0:
        z = 0
    else:
        z = np.power(t, a) * np.exp(-b * t) * np.power(np.log(t + 1 / np.e), c)
    return z


# Estimate diffusion matrix (O-information toy model) ----
def estimate_diffusion_matrix(t: float, params: tuple) -> np.ndarray:
    r"""
    Computes the diffusion matrix of an instantatenous noisy triplet
    interaction as:

    .. math::

        \sigma(t)   &=  \begin{bmatrix}
                        1 & f(t) & g(t)\\
                        0 & 1 & 0\\
                        0 & 0 & 1
                        \end{bmatrix}

    where

    .. math::

        f(t) &= t^{a_{1}}e^{-b_{1}t}\ln^{c_{1}}{(t)}\\
        g(t) &= t^{a_{2}}e^{-b_{2}t}\ln^{c_{2}}{(t)}

    with $a_{i}\geq0$, $b_{i}\geq0$, and $c_{i}\geq0$, for all $i\in\{1, 2\}$.

    Parameters:
    -----------
    t : float
        Current time.
    params : tuple
        Additional parameters required for the diffusion matrix function. The
        values are described by:
            - $a_{i}$: Strength of the polynomial interaction.
            - $b_{i}$: Strength of the exponential interaction.
            - $c_{i}$: Strength of the logarithmic interaction.

    Returns:
    --------
    sigma : np.ndarray
        The computed diffusion matrix.
    """

    # Definition of parameters
    a1 = params[0]
    b1 = params[1]
    c1 = params[2]
    a2 = params[3]
    b2 = params[4]
    c2 = params[5]

    # Definition of diffusion matrix
    sigma = np.identity(3)
    sigma[0][1] = estimate_temporal_strength(t=t, a=a1, b=b1, c=c1)
    sigma[0][2] = estimate_temporal_strength(t=t, a=a2, b=b2, c=c2)
    return sigma


# Estimate components of the temporal integrated diffusion matrix ----
def estimate_dn(
    t: float,
    t0: float,
    n: int,
    params: tuple
) -> float:
    r"""
    Computes the integral of the components diffusion matrix of an
    instantatenous noisy triplet interaction as:

    .. math::

        C   &= \int_{t_{0}}^{t}(\sigma(\tau))^{T}\sigma(\tau)d\tau \\
            &= \begin{bmatrix}
            d_{1}(t) & d_{4}(t) & d_{5}(t) \\
            d_{4}(t) & d_{2}(t) & d_{6}(t) \\
            d_{5}(t) & d_{6}(t) & d_{3}(t)
            \end{bmatrix}

    where

    .. math::

        f(t) &= t^{a_{1}}e^{-b_{1}t}\ln^{c_{1}}{(t)} \\
        g(t) &= t^{a_{2}}e^{-b_{2}t}\ln^{c_{2}}{(t)} \\
        d_{1}(t) &= \int_{t_{0}}^{t}d\tau=t-t_{0} \\
        d_{2}(t) &= \int_{t_{0}}^{t}\left[1+f^{2}(\tau)\right]d\tau \\
        d_{3}(t) &= \int_{t_{0}}^{t}\left[1+g^{2}(\tau)\right]d\tau \\
        d_{4}(t) &= \int_{t_{0}}^{t}f(\tau)d\tau \\
        d_{5}(t) &= \int_{t_{0}}^{t}g(\tau)d\tau \\
        d_{6}(t) &= \int_{t_{0}}^{t}f(\tau)g(\tau)d\tau

    with $a_{i}\geq0$, $b_{i}\geq0$, and $c_{i}\geq0$, for all $i\in\{1, 2\}$.

    Parameters:
    -----------
    t : float
        The upper limit of integration (current time).
    t0 : float
        The lower limit of integration (starting time).
    n : int
        Selection of the computed $d_{n}$ between 1 and 6.
    params : tuple
        Additional parameters required for the diffusion matrix function. The
        values are described by:
            - $a_{i}$: Strength of the polynomial interaction.
            - $b_{i}$: Strength of the exponential interaction.
            - $c_{i}$: Strength of the logarithmic interaction.

    Returns:
    --------
    integral : float
        The computed integral value representing the selected d_{n}.
    """

    # Definition of parameters
    a1 = params[0]
    b1 = params[1]
    c1 = params[2]
    a2 = params[3]
    b2 = params[4]
    c2 = params[5]

    # Construction of the integrand
    if n == 2:
        def integrand(s):
            fn = estimate_temporal_strength(t=s, a=a1, b=b1, c=c1)
            return 1 + np.power(fn, 2)
    elif n == 3:
        def integrand(s):
            gn = estimate_temporal_strength(t=s, a=a2, b=b2, c=c2)
            return 1 + np.power(gn, 2)
    elif n == 4:
        def integrand(s):
            fn = estimate_temporal_strength(t=s, a=a1, b=b1, c=c1)
            return fn
    elif n == 5:
        def integrand(s):
            gn = estimate_temporal_strength(t=s, a=a2, b=b2, c=c2)
            return gn
    elif n == 6:
        def integrand(s):
            fn = estimate_temporal_strength(t=s, a=a1, b=b1, c=c1)
            gn = estimate_temporal_strength(t=s, a=a2, b=b2, c=c2)
            return fn * gn
    else:
        def integrand(s):
            return 0

    # Temporal integration
    if n == 1:
        integral = t - t0
    else:
        integral, _ = quad(
            integrand,
            t0,
            t,
            epsrel=1e-44
        )  # Numerical integration
    return integral


# Estimate drift vector coefficient (O-information toy model) ----
def estimate_drift_vector(z: np.ndarray, params: tuple) -> float:
    r"""
    Computes the drift vector of an instantatenous triplet interaction as
    an elementary symmetric polynomial given by:

    .. math::

        \mu(t)  &=  \mu_{1}(z_{1} + z_{2} + z_{3})\\
                    + \mu_{2}(z_{1}z_{2} + z_{1}z_{3} + z_{2}z_{3})
                    + \mu_{3}z_{1}z_{2}z_{3}

    where $mu_{i}\geq0$, for all $i\in\{1, 2, 3\}$.

    Parameters:
    -----------
    z : np.ndarray
        Value of the Generalized Ito Diffusive Process (GIDP).
    params : tuple
        Additional parameters required for the drift vector function.

    Returns:
    --------
    mu : float
        The computed drift vector.
    """

    # Definition of parameters
    mu1 = params[0]
    mu2 = params[1]
    mu3 = params[2]

    # Definition of symmetric polynomials
    e1 = z[0] + z[1] + z[2]  # x1 + x2 + x3
    e2 = z[0] * z[1] + z[0] * z[2] + z[1] * z[2]  # x1x2 + x1x3 + x2x3
    e3 = z[0] * z[1] * z[2]  # x1x2x3

    # Definition of drift vector
    mu = np.zeros(3)
    mu[0] = mu1 * e1 + mu2 * e2 + mu3 * e3
    return mu


# Estimate O-information of the probability distribution of the toy model ----
def estimate_oinfo(
    t: float,
    t0: float,
    params: tuple
) -> float:
    r"""
    Computes the O-information of an instantatenous noisy triplet interaction
    without drift vector as:

    .. math::

        \Omega(z_{1}, z_{2}, z_{3}) &= \frac{1}{2\ln{2}}\ln{\left(
                                    \frac{D(t) d_{1}(t) d_{2}(t) d_{3}(t)}
                                    {D_{1}(t) D_{2}(t) D_{3}(t)}\right)}

    where

    .. math::

        f(t) &= t^{a_{1}}e^{-b_{1}t}\ln^{c_{1}}{(t)} \\
        g(t) &= t^{a_{2}}e^{-b_{2}t}\ln^{c_{2}}{(t)} \\
        d_{1}(t) &= \int_{t_{0}}^{t}d\tau=t-t_{0} \\
        d_{2}(t) &= \int_{t_{0}}^{t}\left[1+f^{2}(\tau)\right]d\tau \\
        d_{3}(t) &= \int_{t_{0}}^{t}\left[1+g^{2}(\tau)\right]d\tau \\
        d_{4}(t) &= \int_{t_{0}}^{t}f(\tau)d\tau \\
        d_{5}(t) &= \int_{t_{0}}^{t}g(\tau)d\tau \\
        d_{6}(t) &= \int_{t_{0}}^{t}f(\tau)g(\tau)d\tau \\
        D_{1}(t) &= d_{2}(t) d_{3}(t) - d_{6}^{2}(t) \\
        D_{2}(t) &= d_{1}(t) d_{3}(t) - d_{5}^{2}(t) \\
        D_{3}(t) &= d_{1}(t) d_{2}(t) - d_{4}^{2}(t) \\
        D(t) &= \det{\left(C\right)}

    with $a_{i}\geq0$, $b_{i}\geq0$, and $c_{i}\geq0$, for all $i\in\{1, 2\}$.

    Parameters:
    -----------
    t : float
        The upper limit of integration (current time).
    t0 : float
        The lower limit of integration (starting time).
    params : tuple
        Additional parameters required for the diffusion matrix function. The
        values are described by:
            - $a_{i}$: Strength of the polynomial interaction.
            - $b_{i}$: Strength of the exponential interaction.
            - $c_{i}$: Strength of the logarithmic interaction.

    Returns:
    --------
    float
        The computed O-information at time t.
    """

    # Definition of parameters
    d1 = estimate_dn(t=t, t0=t0, n=1, params=params)
    d2 = estimate_dn(t=t, t0=t0, n=2, params=params)
    d3 = estimate_dn(t=t, t0=t0, n=3, params=params)
    d4 = estimate_dn(t=t, t0=t0, n=4, params=params)
    d5 = estimate_dn(t=t, t0=t0, n=5, params=params)
    d6 = estimate_dn(t=t, t0=t0, n=6, params=params)

    # Definition of minors
    D1 = d2 * d3 - np.power(d6, 2)
    D2 = d1 * d3 - np.power(d5, 2)
    D3 = d1 * d2 - np.power(d4, 2)

    # Determinant of the whole matrix
    D = d1 * d2 * d3 + 2 * d4 * d5 * d6
    D = D - d1 * np.power(d6, 2) - d2 * np.power(d5, 2) - d3 * np.power(d4, 2)

    # Estimate O-information
    z = 0.5 * np.log2((D * d1 * d2 * d3) / (D1 * D2 * D3))
    return z


# Simulate an O-information toy model path ----
def simulate_toy_model_sample(
    mu_params: tuple,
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

        \dot{z}_{1}(t) &= \mu(\vec{z}) + \xi_{1} + f(t)\xi_{2} + g(t)\xi_{3} \\
        \dot{z}_{2}(t) &= \xi_{2} \\
        \dot{z}_{3}(t) &= \xi_{3}

    where $\mu\left(\vec{z}\right)$ is the stochastic drift vector, $\xi(t)$ is
    a white noise vector. Also, we have the evolution parameters given by:
        x0           = gidp_args_list[0]
        t0           = gidp_args_list[1]
        tf           = gidp_args_list[2]
        n_steps      = gidp_args_list[3]
        n_simulation = gidp_args_list[4]

    Parameters:
    ---------------------------------------------------------------------------
    mu_params : tuple
        List of stochastic drift vector function parameters (mu_1, mu_2, mu_3).
    sigma_params : tuple
        List of difussion matrix function parameters (a_k, b_k, c_k).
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
        mu = estimate_drift_vector(z=z[j, :], params=mu_params)
        sigma = estimate_diffusion_matrix(t=j*dt, params=sigma_params)

        # Update GIDP value
        z[j + 1, :] = z[j, :] + mu * dt + np.matmul(sigma, dW[j, :])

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

        \dot{z}_{1}(t) &= \mu(\vec{z}) + \xi_{1} + f(t)\xi_{2} + g(t)\xi_{3} \\
        \dot{z}_{2}(t) &= \xi_{2} \\
        \dot{z}_{3}(t) &= \xi_{3}

    where $\mu\left(\vec{z}\right)$ is the stochastic drift vector, $\xi(t)$ is
    a white noise vector. Also, we have the evolution parameters given by:
        x0           = gidp_args_list[k, 0]
        t0           = gidp_args_list[k, 1]
        tf           = gidp_args_list[k, 2]
        n_steps      = gidp_args_list[k, 3]
        n_simulation = gidp_args_list[k, 4]
    for k in {1, 2,..., n_samples}

    Parameters:
    ---------------------------------------------------------------------------
    mu_params : tuple
        List of stochastic drift vector function parameters (mu_1, mu_2, mu_3).
    sigma_params : tuple
        List of difussion matrix function parameters (a_1, b_1, c_1, a_2, b_2,
        c_2).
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


# Estimation of marginal probability density function for the toy model ----
def estimate_marginal_pdf_toy_model(
    t: float,
    t0: float,
    z: np.ndarray,
    z0: np.ndarray,
    params: tuple,
    sequence: str
) -> np.ndarray:
    r"""
    Computes the marginal probability density functions (PDFs) of an
    instantatenous noisy triplet interaction without drift vector from the
    probability density function (PDF):

    .. math::

        \Psi(z_{1}, z_{2}, z_{3}, t) &= \frac{1}{\sqrt{8\pi^{3}D(t)}}
                                        \exp{-\frac{1}{2}w^{T}C^{-1}w}

    where

    .. math::

        w(z)=z-z_{0} \\
        f(t) &= t^{a_{1}}e^{-b_{1}t}\ln^{c_{1}}{(t)} \\
        g(t) &= t^{a_{2}}e^{-b_{2}t}\ln^{c_{2}}{(t)} \\
        d_{1}(t) &= \int_{t_{0}}^{t}d\tau=t-t_{0} \\
        d_{2}(t) &= \int_{t_{0}}^{t}\left[1+f^{2}(\tau)\right]d\tau \\
        d_{3}(t) &= \int_{t_{0}}^{t}\left[1+g^{2}(\tau)\right]d\tau \\
        d_{4}(t) &= \int_{t_{0}}^{t}f(\tau)d\tau \\
        d_{5}(t) &= \int_{t_{0}}^{t}g(\tau)d\tau \\
        d_{6}(t) &= \int_{t_{0}}^{t}f(\tau)g(\tau)d\tau \\
        D_{1}(t) &= d_{2}(t) d_{3}(t) - d_{6}^{2}(t) \\
        D_{2}(t) &= d_{1}(t) d_{3}(t) - d_{5}^{2}(t) \\
        D_{3}(t) &= d_{1}(t) d_{2}(t) - d_{4}^{2}(t) \\
        D(t) &= \det{\left(C\right)}

    with $a_{i}\geq0$, $b_{i}\geq0$, and $c_{i}\geq0$, for all $i\in\{1, 2\}$.

    Parameters:
    -----------
    t : float
        The upper limit of integration (current time).
    t0 : float
        The lower limit of integration (starting time).
    z : np.ndarray
        Value of the TM variable (stochastic variable).
    z0 : np.ndarray
        Initial condition of the TM path.
    params : tuple
        Additional parameters required for the diffusion matrix function. The
        values are described by:
            - $a_{i}$: Strength of the polynomial interaction.
            - $b_{i}$: Strength of the exponential interaction.
            - $c_{i}$: Strength of the logarithmic interaction.
    sequence : str
        Determines the combination of marginal distribution to be estimated.
        The following possibilities are available:
            - '1': Marginal of $z_{1}$.
            - '2': Marginal of $z_{2}$.
            - '3': Marginal of $z_{3}$.
            - '12': Marginal of $z_{1}$ and $z_{2}$.
            - '13': Marginal of $z_{1}$ and $z_{3}$.
            - '23': Marginal of $z_{2}$ and $z_{3}$.
            - In other case, computes the joint PDF.

    Returns:
    --------
    p : float
        The computed marginal PDF at point z and time t.
    """

    # Definition of parameters (diffusion integrals)
    d1 = estimate_dn(t=t, t0=t0, n=1, params=params)
    d2 = estimate_dn(t=t, t0=t0, n=2, params=params)
    d3 = estimate_dn(t=t, t0=t0, n=3, params=params)
    d4 = estimate_dn(t=t, t0=t0, n=4, params=params)
    d5 = estimate_dn(t=t, t0=t0, n=5, params=params)
    d6 = estimate_dn(t=t, t0=t0, n=6, params=params)

    # Definition of matrix minors
    D1 = d2 * d3 - np.power(d6, 2)
    D2 = d1 * d3 - np.power(d5, 2)
    D3 = d1 * d2 - np.power(d4, 2)
    D4 = d5 * d6 - d3 * d4
    D5 = d4 * d6 - d2 * d5
    D6 = d4 * d5 - d1 * d6

    # Determinant of the whole matrix
    D = d1 * d2 * d3 + 2 * d4 * d5 * d6
    D = D - d1 * np.power(d6, 2) - d2 * np.power(d5, 2) - d3 * np.power(d4, 2)

    # Build inverse covariance matrix C
    C = np.array([
        [D1 / D, D4 / D, D5 / D],
        [D4 / D, D2 / D, D6 / D],
        [D5 / D, D6 / D, D3 / D]
    ])

    # Ensure the correct shape of z: (N, 3)
    if z.shape == (3,):
        z = z.reshape(1, 3)
    w = z - z0  # z0: shape (3,), w: shape (N, 3)

    # Estimate of marginal Probability Density Functions (PDF)
    p = np.zeros(w.shape[0])
    for k in range(p.shape[0]):
        if sequence == "1":  # Marginalizing z2 and z3
            exponent = np.power(w[k, 0], 2) / d1
            normalization = np.sqrt(2 * np.pi * d1)
        elif sequence == "2":  # Marginalizing z1 and z3
            exponent = np.power(w[k, 1], 2) / d2
            normalization = np.sqrt(2 * np.pi * d2)
        elif sequence == "3":  # Marginalizing z1 and z2
            exponent = np.power(w[k, 2], 2) / d3
            normalization = np.sqrt(2 * np.pi * d3)
        elif sequence == "12":  # Marginalizing z3
            sub_w = w[k, [0, 1]]
            sub_C = np.array([[d2 / D3, -d4 / D3], [-d4 / D3, d1 / D3]])
            C[np.ix_([0, 1], [0, 1])]
            normalization = np.sqrt(np.power(2 * np.pi, 2) * D3)
            exponent = np.einsum("i,ij,j->", sub_w, sub_C, sub_w)
        elif sequence == "13":  # Marginalizing z2
            sub_w = w[k, [0, 2]]
            sub_C = np.array([[d3 / D2, -d5 / D2], [-d5 / D2, d1 / D2]])
            normalization = np.sqrt(np.power(2 * np.pi, 2) * D2)
            exponent = np.einsum("i,ij,j->", sub_w, sub_C, sub_w)
        elif sequence == "23":  # Marginalizing z1
            sub_w = w[k, [1, 2]]
            sub_C = np.array([[d3 / D1, -d6 / D1], [-d6 / D1, d2 / D1]])
            normalization = np.sqrt(np.power(2 * np.pi, 2) * D1)
            exponent = np.einsum("i,ij,j->", sub_w, sub_C, sub_w)
        else:  # Without Marginalizing
            normalization = np.sqrt(np.power(2 * np.pi, 3) * D)
            exponent = np.einsum("i,ij,j->", w[k, :], C, w[k, :])

        if (normalization == 0) or (t == t0):
            p[k] = 0
        else:
            p[k] = (1 / normalization) * np.exp(-0.5 * exponent)
    return p  # shape (N,)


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
    $z_{0}$, $z_{1}$, $z_{}2$, where $z$ represents the noisy triplet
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
            z_0, z_1, z_2 in an interval $(z_{k}-dz_{k}, z_{k} + dz_{k})$ with
            $dz_{k}=\frac{range(z_{k})}{2 bins(z_{k})}$, for all
            $k\in\{0, 1, 2\}$.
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
            z[:, 1] = df_seq["midpoint_0"].values
            seq_ = "2"
        elif seq == "2":
            z[:, 0] = df_seq["midpoint_1"].values
            seq_ = "1"
        elif seq == "3":
            z[:, 2] = df_seq["midpoint_2"].values
            seq_ = seq
        elif seq == "12":
            z[:, 1] = df_seq["midpoint_0"].values
            z[:, 0] = df_seq["midpoint_1"].values
            seq_ = seq
        elif seq == "13":
            z[:, 1] = df_seq["midpoint_0"].values
            z[:, 2] = df_seq["midpoint_2"].values
            seq_ = "23"
        elif seq == "23":
            z[:, 0] = df_seq["midpoint_1"].values
            z[:, 2] = df_seq["midpoint_2"].values
            seq_ = "13"
        elif seq == "123":
            z[:, 2] = df_seq["midpoint_0"].values
            z[:, 1] = df_seq["midpoint_1"].values
            z[:, 0] = df_seq["midpoint_2"].values
            seq_ = seq
        else:
            raise ValueError("Unknown sequence: {}".format(seq))

        # Estimation of the joint and marginal theoretical PDF (non-drift case)
        df_seq["psi_t"] = estimate_marginal_pdf_toy_model(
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
    of $z_{0}$, $z_{1}$, $z_{}2$, where $z$ represents the noisy triplet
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
            z_0, z_1, z_2 in an interval $(z_{k}-dz_{k}, z_{k} + dz_{k})$ with
            $dz_{k}=\frac{range(z_{k})}{2 bins(z_{k})}$, for all
            $k\in\{0, 1, 2\}$.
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
            z_0, z_1, z_2 in an interval $(z_{k}-dz_{k}, z_{k} + dz_{k})$ with
            $dz_{k}=\frac{range(z_{k})}{2 bins(z_{k})}$, for all
            $k\in\{0, 1, 2\}$.
            - psi_t: Theoretical probability density function of the noisy
            triplet interaction without drift for the given sequence (marginal
            or joint distribution).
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
            - parameter: Name given to the parameters. Fro instance,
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

    def moment_terms(df_seq, coords, psi_col):
        psi_values = df_seq[psi_col].values
        psi_values = psi_values / np.sum(psi_values)
        z = [np.sum(
            np.prod([df_seq[c] for c in comb], axis=0) * psi_values
        ) for comb in coords]
        return z

    df_filtered = df_binned[df_binned["time"] == tau]
    results = []

    for seq, midpoints in configs.items():
        df_seq = df_filtered[df_filtered["seq"] == seq]

        if df_seq.empty:
            continue

        # z values selection (midpoints)
        d = len(midpoints)
        means_coords = [(m,) for m in midpoints]
        cov_coords = [
            (midpoints[i], midpoints[j]) for i in range(d) for j in range(i, d)
        ]

        # Labels for parameters (moments selection)
        param_labels = [f"mean_{i+1}" for i in range(d)] + [
            f"cov_{i+1}{j+1}" for i in range(d) for j in range(i, d)
        ]

        # Estimation of moments around the origin (simulated data)
        psi_moments = moment_terms(
            df_seq=df_seq,
            coords=means_coords + cov_coords,
            psi_col="psi"
        )

        # Estimation of moments around the origin (theoretical approach)
        psi_t_moments = moment_terms(
            df_seq=df_seq,
            coords=means_coords + cov_coords,
            psi_col="psi_t"
        )

        norm_value = np.power(np.sum(np.power(psi_moments, p)), 1 / p)
        norm_value_t = np.power(np.sum(np.power(psi_t_moments, p)), 1 / p)

        df_out = pd.DataFrame({
            "time": tau,
            "seq": seq,
            "parameter": param_labels,
            "value": psi_moments,
            "value_t": psi_t_moments,
            "norm_value": norm_value,
            "norm_value_t": norm_value_t
        })
        results.append(df_out)

    df_ = pd.concat(results, ignore_index=True)

    # Percentage errors (value and norm)
    df_["value_error"] = df_["value_t"] - df_["value"]
    # df_["value_error"] = np.abs(df_["value_error"]) / df_["value_t"]
    # df_["value_error"] = 100 * df_["value_error"]

    df_["norm_error"] = df_["norm_value_t"] - df_["norm_value"]
    df_["norm_error"] = np.abs(df_["norm_error"]) / df_["norm_value_t"]
    df_["norm_error"] = 100 * df_["norm_error"]

    return df_


# Estimate mean and covariance matrix of the binned data for all times ----
def compute_moments(
    df_binned: pd.DataFrame,
    times: list,
    p: float = 2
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
            z_0, z_1, z_2 in an interval $(z_{k}-dz_{k}, z_{k} + dz_{k})$ with
            $dz_{k}=\frac{range(z_{k})}{2 bins(z_{k})}$, for all
            $k\in\{0, 1, 2\}$.
            - psi_t: Theoretical probability density function of the noisy
            triplet interaction without drift for the given sequence (marginal
            or joint distribution).
    times : list
        Times for the estimation of the binned data at a given time.
    p : float
        Exponent in the estimation of p-norm.

    Returns:
    --------
    df_final : pd.DataFrame
        DataFrame with the computed means and second moments:
            - time: Time of the simulated data filtered at tau.
            - seq: Determines the combination of marginal distribution to be
            estimated.
            - parameter: Name given to the parameters. Fro instance,
            ['mean_1', ..., 'mean_i', ..., 'cov_11', ..., 'cov_ij'].
            - value: Expectation value for the respective parameter for psi
            (simulated data).
            - value_t: Expectation value for the respective parameter for psi_t
            (theoretical approach).
    """

    df_final = []
    for t in times:
        df_ = compute_moments_at_tau(df_binned=df_binned, p=p, tau=t)
        df_final.append(df_)

    df_final = pd.concat(df_final)

    return df_final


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
            - $a_{i}$: Strength of the polynomial interaction.
            - $b_{i}$: Strength of the exponential interaction.
            - $c_{i}$: Strength of the logarithmic interaction.
    tau : list or float
        Filtered time over simulated data.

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
    omega_t = estimate_oinfo(t=tau, t0=t0, params=params)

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
            - $a_{i}$: Strength of the polynomial interaction.
            - $b_{i}$: Strength of the exponential interaction.
            - $c_{i}$: Strength of the logarithmic interaction.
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
