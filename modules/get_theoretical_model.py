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

# Global options ----
warnings.filterwarnings("ignore")
pd.options.mode.chained_assignment = None
pd.set_option("display.max_columns", None)


# Define temporal strength ----
def estimate_temporal_strength(
    t: np.ndarray,
    a: float,
    b: float,
    c: float,
    k: float
) -> np.ndarray:
    r"""
    Compute the temporal strength of the correlated noises in the O-information
    toy model as:

    .. math::

        f(t) &= k t^{a}e^{-bt}\ln^{c}{(t + 1)}

    with $a\geq0$, $b\geq0$, and $c\geq0$. Also, $k\in[0,1]$ represents the
    amplitude of the temporal strength.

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
            - $k$: Amplitude of the temporal strength.

    Returns:
    --------
    z : np.ndarray
        The computed temporal strength.
    """

    z = k * np.power(t, a) * np.exp(-b * t) * np.power(np.log(t + 1), c)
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

        f(t) &= k_{1} t^{a_{1}}e^{-b_{1}t}\ln^{c_{1}}{(t + 1)}\\
        g(t) &= k_{2} t^{a_{2}}e^{-b_{2}t}\ln^{c_{2}}{(t + 1)}

    with $a_{i}\geq0$, $b_{i}\geq0$, $c_{i}\geq0$, and $k_{i}\in[0,1]$ for all
    $i\in\{1, 2\}$.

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
            - $k_{i}$: Amplitude of the temporal strength.

    Returns:
    --------
    sigma : np.ndarray
        The computed diffusion matrix.
    """

    # Definition of parameters
    a1 = params[0]
    b1 = params[1]
    c1 = params[2]
    k1 = params[3]
    a2 = params[4]
    b2 = params[5]
    c2 = params[6]
    k2 = params[7]

    # Definition of diffusion matrix
    sigma = np.identity(3)
    sigma[0][1] = estimate_temporal_strength(t=t, a=a1, b=b1, c=c1, k=k1)
    sigma[0][2] = estimate_temporal_strength(t=t, a=a2, b=b2, c=c2, k=k2)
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

        f(t) &= k_{1} t^{a_{1}}e^{-b_{1}t}\ln^{c_{1}}{(t + 1)} \\
        g(t) &= k_{2} t^{a_{2}}e^{-b_{2}t}\ln^{c_{2}}{(t + 1)} \\
        d_{1}(t) &= \int_{t_{0}}^{t}d\tau=t-t_{0} \\
        d_{2}(t) &= \int_{t_{0}}^{t}\left[1+f^{2}(\tau)\right]d\tau \\
        d_{3}(t) &= \int_{t_{0}}^{t}\left[1+g^{2}(\tau)\right]d\tau \\
        d_{4}(t) &= \int_{t_{0}}^{t}f(\tau)d\tau \\
        d_{5}(t) &= \int_{t_{0}}^{t}g(\tau)d\tau \\
        d_{6}(t) &= \int_{t_{0}}^{t}f(\tau)g(\tau)d\tau

    with $a_{i}\geq0$, $b_{i}\geq0$, $c_{i}\geq0$, and $k_{i}\in[0,1]$ for all
    $i\in\{1, 2\}$.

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
            - $k_{i}$: Amplitude of the temporal strength.

    Returns:
    --------
    integral : float
        The computed integral value representing the selected d_{n}.
    """

    # Definition of parameters
    a1 = params[0]
    b1 = params[1]
    c1 = params[2]
    k1 = params[3]
    a2 = params[4]
    b2 = params[5]
    c2 = params[6]
    k2 = params[7]

    # Construction of the integrand
    if n == 2:
        def integrand(s):
            fn = estimate_temporal_strength(t=s, a=a1, b=b1, c=c1, k=k1)
            return 1 + np.power(fn, 2)
    elif n == 3:
        def integrand(s):
            gn = estimate_temporal_strength(t=s, a=a2, b=b2, c=c2, k=k2)
            return 1 + np.power(gn, 2)
    elif n == 4:
        def integrand(s):
            fn = estimate_temporal_strength(t=s, a=a1, b=b1, c=c1, k=k1)
            return fn
    elif n == 5:
        def integrand(s):
            gn = estimate_temporal_strength(t=s, a=a2, b=b2, c=c2, k=k2)
            return gn
    elif n == 6:
        def integrand(s):
            fn = estimate_temporal_strength(t=s, a=a1, b=b1, c=c1, k=k1)
            gn = estimate_temporal_strength(t=s, a=a2, b=b2, c=c2, k=k2)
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

        f(t) &= k_{1} t^{a_{1}}e^{-b_{1}t}\ln^{c_{1}}{(t + 1)} \\
        g(t) &= k_{2} t^{a_{2}}e^{-b_{2}t}\ln^{c_{2}}{(t + 1)} \\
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

    with $a_{i}\geq0$, $b_{i}\geq0$, $c_{i}\geq0$, and $k_{i}\in[0,1]$ for all
    $i\in\{1, 2\}$.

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
        f(t) &= k_{1} t^{a_{1}}e^{-b_{1}t}\ln^{c_{1}}{(t)} \\
        g(t) &= k_{2} t^{a_{2}}e^{-b_{2}t}\ln^{c_{2}}{(t)} \\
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

    with $a_{i}\geq0$, $b_{i}\geq0$, $c_{i}\geq0$, and $k_{i}\in[0,1]$ for all
    $i\in\{1, 2\}$.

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
