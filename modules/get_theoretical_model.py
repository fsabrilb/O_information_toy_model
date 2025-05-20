# -*- coding: utf-8 -*-
"""
Created on Mon March 03 2025

@author: Felipe Abril Bermúdez
"""

# Libraries ----
import warnings
import numpy as np  # type: ignore
import pandas as pd  # type: ignore

from scipy.integrate import quad  # type: ignore
from scipy.stats import multivariate_normal  # type: ignore

# Global options ----
warnings.filterwarnings("ignore")
pd.options.mode.chained_assignment = None
pd.set_option("display.max_columns", None)


# Define temporal strength ----
def estimate_temporal_strength(
    t: np.ndarray,
    alpha: float,
    beta: float,
    gamma: float,
    phi: float
) -> np.ndarray:
    r"""
    Compute the temporal strength of the correlated noises in the O-information
    toy model as:

    .. math::

        \Phi(t) &= \varphi t^{\alpha}e^{-\beta t}\ln^{\gamma}{(t+1)}

    with $\alpha\geq0$, $\beta\geq0$, and $\gamma\geq0$. Also, $\varphi\geq0$
    represents the amplitude of the temporal strength.

    Parameters:
    -----------
    t : np.ndarray
        Current time.
    params : tuple
        Additional parameters required for the temporal strength function. The
        values are described by:
            - $\alpha$: Strength of the polynomial interaction.
            - $\beta$: Strength of the exponential interaction.
            - $\gamma$: Strength of the logarithmic interaction.
            - $\varphi$: Amplitude of the temporal strength.

    Returns:
    --------
    z : np.ndarray
        The computed temporal strength.
    """

    z = np.power(t, alpha)
    z = z * np.exp(-beta * t)
    z = z * np.power(np.log(t + 1), gamma) * phi
    return z


# Estimate diffusion matrix (O-information toy model) ----
def estimate_diffusion_matrix(t: float, params: tuple) -> np.ndarray:
    r"""
    Computes the diffusion matrix of an instantatenous noisy triplet
    interaction as:

    .. math::

        \varrho(t)  &=  \begin{bmatrix}
                        \sigma_{1} & 0 & 0\\
                        f_{2}(t) & \sigma_{2} & 0\\
                        f_{3}(t) & 0 & \sigma_{3}
                        \end{bmatrix}

    where

    .. math::

        f_{2}(t) &= \Phi(t, \alpha_{1}, \beta_{1}, \gamma_{1}, \varphi_{1})\\
        f_{3}(t) &= \Phi(t, \alpha_{2}, \beta_{2}, \gamma_{2}, \varphi_{2})

    with $\alpha_{i}\geq0$, $\beta_{i}\geq0$, $\gamma_{i}\geq0$, and
    $\varphi_{i}=k_{i}\sigma_{1}$, with $k_{i}\in[0,1]$ for all $i\in\{1, 2\}$.
    Also, $\sigma_{j}\geq0$, for all $j\in\{1, 2, 3\}$.

    Parameters:
    -----------
    t : float
        Current time.
    params : tuple
        Additional parameters required for the diffusion matrix function. The
        values are described by:
            - $\sigma_{j}$: Strength of the white noise.
            - $\alpha_{i}$: Strength of the polynomial interaction.
            - $\beta_{i}$: Strength of the exponential interaction.
            - $\gamma_{i}$: Strength of the logarithmic interaction.
            - $\varphi_{i}$: Amplitude of the temporal strength.

    Returns:
    --------
    rho : np.ndarray
        The computed 'diffusion' matrix.
    """

    # Definition of parameters
    sigma_1 = params[0]
    sigma_2 = params[1]
    sigma_3 = params[2]
    alpha_1 = params[3]
    beta_1 = params[4]
    gamma_1 = params[5]
    k1 = params[6]
    alpha_2 = params[7]
    beta_2 = params[8]
    gamma_2 = params[9]
    k2 = params[10]

    # Definition of diffusion matrix
    rho = np.identity(3)
    rho[0][0] = sigma_1
    rho[1][1] = sigma_2
    rho[2][2] = sigma_3
    rho[1][0] = estimate_temporal_strength(
        t=t,
        alpha=alpha_1,
        beta=beta_1,
        gamma=gamma_1,
        phi=k1*sigma_1
    )
    rho[2][0] = estimate_temporal_strength(
        t=t,
        alpha=alpha_2,
        beta=beta_2,
        gamma=gamma_2,
        phi=k2*sigma_1
    )
    return rho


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

        D(t)&= \int_{t_{0}}^{t}(\sigma(\tau))^{T}\sigma(\tau)d\tau \\
            &= \begin{bmatrix}
            d_{1}(t) & d_{4}(t) & d_{5}(t) \\
            d_{4}(t) & d_{2}(t) & d_{6}(t) \\
            d_{5}(t) & d_{6}(t) & d_{3}(t)
            \end{bmatrix}

    where

    .. math::

        f_{2}(t) &= \Phi(t, \alpha_{1}, \beta_{1}, \gamma_{1}, \varphi_{1}) \\
        f_{3}(t) &= \Phi(t, \alpha_{2}, \beta_{2}, \gamma_{2}, \varphi_{2}) \\
        d_{1}(t) &= \sigma_{1}^{2}(t-t_{0}) \\
        d_{2}(t) &= \int_{t_{0}}^{t}[\sigma_{2}^{2}+f_{2}^{2}(\tau)]d\tau \\
        d_{3}(t) &= \int_{t_{0}}^{t}[\sigma_{3}^{2}+f_{3}^{2}(\tau)]d\tau \\
        d_{4}(t) &= \int_{t_{0}}^{t}\sigma_{1}f_{2}(\tau)d\tau \\
        d_{5}(t) &= \int_{t_{0}}^{t}\sigma_{1}f_{3}(\tau)d\tau \\
        d_{6}(t) &= \int_{t_{0}}^{t}f_{2}(\tau)f_{3}(\tau)d\tau

    with $\alpha_{i}\geq0$, $\beta_{i}\geq0$, $\gamma_{i}\geq0$, and
    $\varphi_{i}=k_{i}\sigma_{1}$, with $k_{i}\in[0,1]$ for all $i\in\{1, 2\}$.
    Also, $\sigma_{j}\geq0$, for all $j\in\{1, 2, 3\}$.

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
            - $\sigma_{j}$: Strength of the white noise.
            - $\alpha_{i}$: Strength of the polynomial interaction.
            - $\beta_{i}$: Strength of the exponential interaction.
            - $\gamma_{i}$: Strength of the logarithmic interaction.
            - $k_{i}$: Amplitude of the temporal strength.

    Returns:
    --------
    integral : float
        The computed integral value representing the selected d_{n}.
    """

    # Definition of parameters
    sigma_1 = params[0]
    sigma_2 = params[1]
    sigma_3 = params[2]
    alpha_1 = params[3]
    beta_1 = params[4]
    gamma_1 = params[5]
    k1 = params[6]
    alpha_2 = params[7]
    beta_2 = params[8]
    gamma_2 = params[9]
    k2 = params[10]

    # Construction of the integrand
    if n == 2:
        def integrand(s):
            f2n = estimate_temporal_strength(
                t=s,
                alpha=alpha_1,
                beta=beta_1,
                gamma=gamma_1,
                phi=k1*sigma_1
            )
            return np.power(sigma_2, 2) + np.power(f2n, 2)
    elif n == 3:
        def integrand(s):
            f3n = estimate_temporal_strength(
                t=s,
                alpha=alpha_2,
                beta=beta_2,
                gamma=gamma_2,
                phi=k2*sigma_1
            )
            return np.power(sigma_3, 2) + np.power(f3n, 2)
    elif n == 4:
        def integrand(s):
            f2n = estimate_temporal_strength(
                t=s,
                alpha=alpha_1,
                beta=beta_1,
                gamma=gamma_1,
                phi=k1*sigma_1
            )
            return sigma_1 * f2n
    elif n == 5:
        def integrand(s):
            f3n = estimate_temporal_strength(
                t=s,
                alpha=alpha_2,
                beta=beta_2,
                gamma=gamma_2,
                phi=k2*sigma_1
            )
            return sigma_1 * f3n
    elif n == 6:
        def integrand(s):
            f2n = estimate_temporal_strength(
                t=s,
                alpha=alpha_1,
                beta=beta_1,
                gamma=gamma_1,
                phi=k1*sigma_1
            )
            f3n = estimate_temporal_strength(
                t=s,
                alpha=alpha_2,
                beta=beta_2,
                gamma=gamma_2,
                phi=k2*sigma_1
            )
            return f2n * f3n
    else:
        def integrand(s):
            return 0

    # Temporal integration
    if n == 1:
        integral = np.power(sigma_1, 2) * (t - t0)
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

        m(t)    &= m_{1}(z_{1} + z_{2} + z_{3})\\
                + m_{2}(z_{1}z_{2} + z_{1}z_{3} + z_{2}z_{3})
                + m_{3}z_{1}z_{2}z_{3}

    where $m_{i}\in\mathbb{R}$, for all $i\in\{1, 2, 3\}$.

    Parameters:
    -----------
    z : np.ndarray
        Value of the Generalized Ito Diffusive Process (GIDP).
    params : tuple
        Additional parameters required for the drift vector function.

    Returns:
    --------
    m : float
        The computed drift vector.
    """

    # Definition of parameters
    m1 = params[0]
    m2 = params[1]
    m3 = params[2]

    # Definition of symmetric polynomials
    e1 = z[0] + z[1] + z[2]  # x1 + x2 + x3
    e2 = z[0] * z[1] + z[0] * z[2] + z[1] * z[2]  # x1x2 + x1x3 + x2x3
    e3 = z[0] * z[1] * z[2]  # x1x2x3

    # Definition of drift vector
    m = np.zeros(3)
    m[0] = m1 * e1 + m2 * e2 + m3 * e3
    return m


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

        \Omega(t)   &= \frac{1}{2\ln{2}}\ln{\left(
                    \frac{\det{\left(D(t)\right)} d_{1}(t) d_{2}(t) d_{3}(t)}
                    {D_{1}(t) D_{2}(t) D_{3}(t)}\right)}

    where

    .. math::

        f_{2}(t) &= \Phi(t, \alpha_{1}, \beta_{1}, \gamma_{1}, \varphi_{1}) \\
        f_{3}(t) &= \Phi(t, \alpha_{2}, \beta_{2}, \gamma_{2}, \varphi_{2}) \\
        d_{1}(t) &= \sigma_{1}^{2}(t-t_{0}) \\
        d_{2}(t) &= \int_{t_{0}}^{t}[\sigma_{2}^{2}+f_{2}^{2}(\tau)]d\tau \\
        d_{3}(t) &= \int_{t_{0}}^{t}[\sigma_{3}^{2}+f_{3}^{2}(\tau)]d\tau \\
        d_{4}(t) &= \int_{t_{0}}^{t}\sigma_{1}f_{2}(\tau)d\tau \\
        d_{5}(t) &= \int_{t_{0}}^{t}\sigma_{1}f_{3}(\tau)d\tau \\
        d_{6}(t) &= \int_{t_{0}}^{t}f_{2}(\tau)f_{3}(\tau)d\tau \\
        D_{1}(t) &= d_{2}(t) d_{3}(t) - d_{6}^{2}(t) \\
        D_{2}(t) &= d_{1}(t) d_{3}(t) - d_{5}^{2}(t) \\
        D_{3}(t) &= d_{1}(t) d_{2}(t) - d_{4}^{2}(t)

    with $\alpha_{i}\geq0$, $\beta_{i}\geq0$, $\gamma_{i}\geq0$, and
    $\varphi_{i}=k_{i}\sigma_{1}$, with $k_{i}\in[0,1]$ for all $i\in\{1, 2\}$.
    Also, $\sigma_{j}\geq0$, for all $j\in\{1, 2, 3\}$, and $D(t)$ is the
    covariance matrix.

    Parameters:
    -----------
    t : float
        The upper limit of integration (current time).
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


# Estimation of marginal probability density function for the toy model ----
def estimate_marginal_pdf_toy_model(
    t: float,
    t0: float,
    z: np.ndarray,
    z0: np.ndarray,
    mu_params: tuple,
    sigma_params: tuple,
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

        w(z)=z-z_{0}-\mu(t-t_{0}) \\
        f_{2}(t) &= \Phi(t, \alpha_{1}, \beta_{1}, \gamma_{1}, \varphi_{1}) \\
        f_{3}(t) &= \Phi(t, \alpha_{2}, \beta_{2}, \gamma_{2}, \varphi_{2}) \\
        d_{1}(t) &= \sigma_{1}^{2}(t-t_{0}) \\
        d_{2}(t) &= \int_{t_{0}}^{t}[\sigma_{2}^{2}+f_{2}^{2}(\tau)]d\tau \\
        d_{3}(t) &= \int_{t_{0}}^{t}[\sigma_{3}^{2}+f_{3}^{2}(\tau)]d\tau \\
        d_{4}(t) &= \int_{t_{0}}^{t}\sigma_{1}f_{2}(\tau)d\tau \\
        d_{5}(t) &= \int_{t_{0}}^{t}\sigma_{1}f_{3}(\tau)d\tau \\
        d_{6}(t) &= \int_{t_{0}}^{t}f_{2}(\tau)f_{3}(\tau)d\tau \\
        D_{1}(t) &= d_{2}(t) d_{3}(t) - d_{6}^{2}(t) \\
        D_{2}(t) &= d_{1}(t) d_{3}(t) - d_{5}^{2}(t) \\
        D_{3}(t) &= d_{1}(t) d_{2}(t) - d_{4}^{2}(t)

    with $\alpha_{i}\geq0$, $\beta_{i}\geq0$, $\gamma_{i}\geq0$, and
    $\varphi_{i}=k_{i}\sigma_{1}$, with $k_{i}\in[0,1]$ for all $i\in\{1, 2\}$.
    Also, $\sigma_{j}\geq0$, for all $j\in\{1, 2, 3\}$, and $D(t)$ is the
    covariance matrix.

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
    mu_params : tuple
        Additional parameters required for the constant drift over Brownian
        motions. The values are described by:
            - $\mu_{j}$: Drift of the Brownian motion.
    sigma_params : tuple
        Additional parameters required for the diffusion matrix function. The
        values are described by:
            - $\sigma_{j}$: Strength of the white noise.
            - $\alpha_{i}$: Strength of the polynomial interaction.
            - $\beta_{i}$: Strength of the exponential interaction.
            - $\gamma_{i}$: Strength of the logarithmic interaction.
            - $k_{i}$: Amplitude of the temporal strength.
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

    # Definition of drift parameters (Brownian motion)
    mu1 = mu_params[0]
    mu2 = mu_params[1]
    mu3 = mu_params[2]
    mut = np.array([mu1, mu2, mu3]) * (t - t0)

    # Definition of parameters (diffusion integrals)
    d1 = estimate_dn(t=t, t0=t0, n=1, params=sigma_params)
    d2 = estimate_dn(t=t, t0=t0, n=2, params=sigma_params)
    d3 = estimate_dn(t=t, t0=t0, n=3, params=sigma_params)
    d4 = estimate_dn(t=t, t0=t0, n=4, params=sigma_params)
    d5 = estimate_dn(t=t, t0=t0, n=5, params=sigma_params)
    d6 = estimate_dn(t=t, t0=t0, n=6, params=sigma_params)

    # Build covariance matrix D
    D = np.array([
        [d1, d4, d5],
        [d4, d2, d6],
        [d5, d6, d3]
    ])

    # Ensure the correct shape of z: (N, 3)
    if z.shape == (3,):
        z = z.reshape(1, 3)
    w = z - z0 - mut  # z0: shape (3,), w: shape (N, 3)

    # Estimate of marginal Probability Density Functions (PDF)
    p = np.zeros(w.shape[0])
    for k in range(p.shape[0]):
        if sequence == "1":  # Marginalizing z2 and z3}
            x = w[k, 0]
            cov = D[0][0]
        elif sequence == "2":  # Marginalizing z1 and z3
            x = w[k, 1]
            cov = D[1][1]
        elif sequence == "3":  # Marginalizing z1 and z2
            x = w[k, 2]
            cov = D[2][2]
        elif sequence == "12":  # Marginalizing z3
            x = w[k, [0, 1]]
            cov = np.array([[d1, d4], [d4, d2]])
        elif sequence == "13":  # Marginalizing z2
            x = w[k, [0, 2]]
            cov = np.array([[d1, d5], [d5, d3]])
        elif sequence == "23":  # Marginalizing z1
            x = w[k, [1, 2]]
            cov = np.array([[d2, d6], [d6, d3]])
        else:  # Without Marginalizing
            x = w[k, :]
            cov = D

        p[k] = multivariate_normal.pdf(x=x, cov=cov)
    return p  # shape (N,)
