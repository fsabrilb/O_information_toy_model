# -*- coding: utf-8 -*-
"""
Created on Mon March 03 2025

@author: Felipe Abril Bermúdez
"""

# Libraries ----
import re
import warnings
import numpy as np  # type: ignore
import pandas as pd  # type: ignore
# import misc_functions as mf  # type: ignore
import matplotlib.pyplot as plt  # type: ignore
import matplotlib.ticker as mtick  # type: ignore
import matplotlib.gridspec as gridspec  # type: ignore


from matplotlib import cm, colormaps, colors  # type: ignore
from matplotlib import rcParams  # type: ignore
from matplotlib.colors import Normalize  # type: ignore # noqa: 501

# Global options ----
warnings.filterwarnings("ignore")


# Estimate O-information -----
def o_info(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray
) -> np.ndarray:
    r"""
    Estimate the O-information in terms of the correlation coefficients
    $x=\rho_{12}$, $y=\rho_{13}$, and $z=\rho_{23}$, as:

    .. math::

        \Omega  &= \frac{1}{2\ln{2}}\ln{\left(
                \frac{1+2xyz-x^{2}-y^{2}-z^{2}}
                {(1-x^{2})(1-y^{2})(1-z^{2})}\right)}

    Parameters:
    -----------
    x : np.ndarray
        Correlation coefficient between $z_{1}$ and $z_{2}$
    y : np.ndarray
        Correlation coefficient between $z_{1}$ and $z_{3}$
    z : np.ndarray
        Correlation coefficient between $z_{2}$ and $z_{3}$

    Returns:
    --------
    omega : np.ndarray
        O-information value
    """
    s1 = x * y * z
    s2 = np.power(x, 2)
    s3 = np.power(y, 2)
    s4 = np.power(z, 2)
    s5 = (1 - s2) * (1 - s3) * (1 - s4)
    s6 = 1 + 2 * s1 - s2 - s3 - s4
    s5 = np.where(s5 > 0, s5, np.nan)
    s6 = np.where(s6 > 0, s6, np.nan)
    return 0.5 * np.log2(s6 / s5)


# Estimate O-information sign -----
def o_info_sign(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray
) -> np.ndarray:
    r"""
    Estimate the O-information sign in terms of the correlation coefficients
    $x=\rho_{12}$, $y=\rho_{13}$, and $z=\rho_{23}$, functional as:

    .. math::

        g_{\Omega}  &= 1+2xyz-x^{2}y^{2}-x^{2}z^{2}-y^{2}z^{2}+(xyz)^{2}

    Parameters:
    -----------
    x : np.ndarray
        Correlation coefficient between $z_{1}$ and $z_{2}$
    y : np.ndarray
        Correlation coefficient between $z_{1}$ and $z_{3}$
    z : np.ndarray
        Correlation coefficient between $z_{2}$ and $z_{3}$

    Returns:
    --------
    omega : np.ndarray
        O-information sign functional value $g_{\Omega}$.
    """
    s1 = x * y * z
    s2 = np.power(x * y, 2)
    s3 = np.power(x * z, 2)
    s4 = np.power(y * z, 2)
    s5 = np.power(x * y * z, 2)
    return 2 * s1 - s2 - s3 - s4 + s5


# Create sign-triangle helper -----
def plot_triangle_with_signed_nodes(
    ax,
    center: tuple,
    size: float,
    signs: dict,
    linewidths: dict,
    marker_sizes: dict,
    node_names: bool = False,
    fontsize: float = 8
):
    r"""
    Draw an equilateral triangle centered at `center` with vertex labels
    $x=\rho_{12}$, $y=\rho_{13}$, and $z=\rho_{23}$.

    Parameters:
    -----------
    ax:
        Axes of the figure to include the triangle
    center : tuple
        Position of the center of equilateral triangle
    size : float
        Size of the triangle (lines)
    signs : dict
        Sign of the correlation coefficients. Node color encodes positive sign
        as black lines, and negative sign as blue lines. Default value is:
        {'rho_12': +1/-1, 'rho_13': +1/-1, 'rho_23': +1/-1}
    linewidths : dict
        Linewidths of the ith to jth node of the triangle. Default value is:
        {'rho_12': 1, 'rho_13': 1, 'rho_23': 1}
    marker_sizes : dict
        Marker sizes of the nodes of the triangle. Default value is:
        {'rho_12': 1, 'rho_13': 1, 'rho_23': 1}
    node_names : bool
        Decide when the label of the nodes are included in the triangle.
        Default value is False
    fontsize : float
        Fontsize. Default values is 8

    Returns:
    --------
    None
    """

    cx, cy = center
    h = size * np.sqrt(3) / 2.0  # Height
    v_top = np.array([cx, cy + h / 1.5])         # z1
    v_left = np.array([cx - size/2, cy - h/3])   # z2
    v_right = np.array([cx + size/2, cy - h/3])  # z3

    # Plot auxiliar functions
    def edge_color(z: float):
        return "#000000" if z > 0 else "#004B87"

    def edge_linetype(z: float):
        return "-" if z > 0 else "--"

    # Dictionary for plotting edges
    dicc_edges = {
        "rho_12": [v_top, v_left],    # Edge z1 - z2 (rho_12)
        "rho_13": [v_top, v_right],   # Edge z1 - z3 (rho_13)
        "rho_23": [v_left, v_right],  # Edge z2 - z3 (rho_23)
    }
    for edge_name, (node_1, node_2) in dicc_edges.items():
        ax.plot(
            [node_1[0], node_2[0]],
            [node_1[1], node_2[1]],
            c=edge_color(signs[edge_name]),
            ls=edge_linetype(signs[edge_name]),
            lw=linewidths[edge_name],
            marker="o",
            ms=marker_sizes[edge_name],
            mfc="black",
            mec="black"
        )

    off = 0.08
    dicc_nodes = {
        "1": [v_top, 0, off],       # z1
        "2": [v_left, -off, -off],  # z2
        "3": [v_right, off, -off],  # z3
    }

    if node_names:
        for node_id, (position, dx, dy) in dicc_nodes.items():
            ax.text(
                position[0] + dx,
                position[1] + dy,
                r"$z_{{{}}}$".format(node_id),
                fontsize=fontsize,
                ha="center",
                va="center",
                color="black"
            )


# Figure 1: Plot correlation space for non-drift case ----
def plot_correlation_space(
    df_oinfo: pd.DataFrame,
    points: int = 400,
    rhos: tuple = [0, 0, 0],
    width: float = 8,
    height: float = 8,
    fontsize_labels: float = 13.5,
    contour_lw: float = 1.0,
    centers: tuple = [
        (0.25,  0.25),   # First quadrant
        (-0.75,  0.25),  # Second quadrant
        (-0.75, -0.75),  # Third quadrant
        (0.25, -0.75)   # Fourth quadrant
    ],
    nx_breaks: int = 10,
    ny_breaks: int = 10,
    usetex: bool = False
):
    r"""
    Plot the correlation space (O-information as Z-level in a heat map) of
    triplet without drift vector.

    Parameters:
    -----------
    df_oinfo : pd.DataFrame
        DataFrame with the O-information value:
            - time: Time of the simulated data filtered at tau.
            - omega: O-information of the simulated data estimated with the HoI
            library.
            - omega_t: Theoretical O-information of the noisy triplet
            interaction without drift for the given sequence (marginal or joint
            distribution).
    points : int
        Number of points used per axis for heat map
    rhos : tuple
        Fixed rhos to fix z-level for the O-information heat map
    width : int
        Width of final plot (default value 8)
    height : int
        Height of final plot (default value 8)
    fontsize_labels : float
        Font size in axis labels (default value 13.5)
    contour_lw : float
        Linewidth of the contour used to plot different regions, namely:
            - R1: Omega well-defined, i.e., the term inside the logarithm is
            positive.
            - R2: Omega <= 0, the synergistic region.
            - R3: Omega >= 0, the redundant region.
    centers : tuple
        Triangles centerse per quadrant
    nx_breaks : int
        Number of divisions in x-axis (default value 10)
    ny_breaks : int
        Number of divisions in y-axis (default value 10)
    usetex : bool
        Use LaTeX for renderized plots (default value False)

    Returns:
    --------
    fig
        Figure of the theoretical correlation space of the O-information.
    ax
        Axes of the theoretical correlation space of the O-information to add
        more plots.
    """
    # ----- grid and z-values -----
    xs = np.linspace(-1, 1, points)
    ys = np.linspace(-1, 1, points)
    X, Y = np.meshgrid(xs, ys)

    # Auxiliary plot function
    def estimate_level(x, y, z):
        s1 = x * y * z
        s2 = np.power(x, 2)
        s3 = np.power(y, 2)
        s4 = np.power(z, 2)
        return 1 + 2 * s1 - s2 - s3 - s4

    # Negatives/zeros, and positives regions
    negative_cmap = colormaps["OrRd_r"]
    positive_cmap = colormaps["YlGn"]
    positive_cmap.set_under("white")

    # Initialize Plot data
    rcParams.update({
        "font.family": "serif",
        "text.usetex": usetex,
        "pgf.rcfonts": False
    })

    # Create figure
    fig = plt.figure(figsize=(width, height))  # Width x Height
    gs = gridspec.GridSpec(
        nrows=2,
        ncols=2,
        figure=fig,
        wspace=0.26,
        hspace=0.07,
        left=0.01,
        right=0.89,
        width_ratios=[1, 1],  # ncols
        height_ratios=[0.8, 0.2]  # nrows
    )
    ax_1 = fig.add_subplot(gs[0, 0])
    ax_2 = fig.add_subplot(gs[0, 1])
    ax_3 = fig.add_subplot(gs[1, :])
    ax = [ax_1, ax_2, ax_3]

    # Correlation space (Part A and B) -------------------------------------- #
    rho_12, rho_13, z_value = rhos
    if z_value > 0:
        zs = [-z_value / 4, z_value]
    else:
        zs = [-z_value, z_value / 4]

    for i, z_ in enumerate(zs):
        # Precompute Z and determine global positive scale for consistency
        Z = o_info(X, Y, z_)
        Z0 = estimate_level(X, Y, z_)

        global_min = np.nanmin(Z)
        global_max = np.nanmax(Z)
        Zneg = np.ma.masked_where(Z > 0, Z)   # <= 0 remain
        Zpos = np.ma.masked_where(Z <= 0, Z)  # > 0 remain

        # Negatives or zeros: Synergistic region
        if np.any(~Zneg.mask):
            ax[i].imshow(
                np.power(2, 2 * Zneg),
                extent=[-1, 1, -1, 1],
                origin="lower",
                aspect="equal",
                vmin=np.power(2, 2 * global_min),
                vmax=1.0,
                cmap=negative_cmap
            )

        # Positives: shared normalization for all subplots
        if np.any(~Zpos.mask):
            ax[i].imshow(
                np.power(2, 2 * Zpos),
                extent=[-1, 1, -1, 1],
                origin="lower",
                aspect="equal",
                vmin=1.0,
                vmax=np.power(2, 2 * global_max),
                cmap=positive_cmap
            )

        # Boundary (Omega well-defined (R1), Synergy (R2), and Redundancy (R3))
        lw = contour_lw
        ax[i].contour(X, Y, Z0, levels=[0], colors="#8B0000", linewidths=lw)
        ax[i].contour(X, Y, Z, levels=[0], colors="#145A32", linewidths=lw)

        # Quadrant guides
        ax[i].axhline(0, lw=0.8, alpha=0.8)
        ax[i].axvline(0, lw=0.8, alpha=0.8)

        # Triangle per quadrant with node sign colors
        sgn_z = +1 if z_ >= 0 else -1
        lwt, ns = 1.5, 5.0  # Triangles linewidth and Node size
        signs = [
            {"rho_12": +1, "rho_13": +1, "rho_23": sgn_z},  # First quadrant
            {"rho_12": -1, "rho_13": +1, "rho_23": sgn_z},  # Second quadrant
            {"rho_12": -1, "rho_13": -1, "rho_23": sgn_z},  # Third quadrant
            {"rho_12": +1, "rho_13": -1, "rho_23": sgn_z}   # Fourth quadrant
        ]
        linewidths = [
            {"rho_12": lwt, "rho_13": lwt, "rho_23": lwt},  # First quadrant
            {"rho_12": lwt, "rho_13": lwt, "rho_23": lwt},  # Second quadrant
            {"rho_12": lwt, "rho_13": lwt, "rho_23": lwt},  # Third quadrant
            {"rho_12": lwt, "rho_13": lwt, "rho_23": lwt}   # Fourth quadrant
        ]
        marker_sizes = [
            {"rho_12": ns, "rho_13": ns, "rho_23": ns},  # First quadrant
            {"rho_12": ns, "rho_13": ns, "rho_23": ns},  # Second quadrant
            {"rho_12": ns, "rho_13": ns, "rho_23": ns},  # Third quadrant
            {"rho_12": ns, "rho_13": ns, "rho_23": ns}   # Fourth quadrant
        ]
        node_names = [True, False, False, False]
        for k in range(4):
            plot_triangle_with_signed_nodes(
                ax=ax[i],
                center=centers[i][k],
                size=0.25,
                signs=signs[k],
                linewidths=linewidths[k],
                marker_sizes=marker_sizes[k],
                node_names=node_names[k],
                fontsize=fontsize_labels
            )

        ax[i].set_xlim(-1, 1)
        ax[i].set_ylim(-1, 1)
        ax[i].set_title(
            "(" + chr(97 + i) + rf") $\rho_{{23}}=$ {z_:.3f}",
            loc="left",
            y=1.005,
            fontsize=fontsize_labels
        )
        ax[i].set_xlabel(r"$\rho_{12}$", fontsize=fontsize_labels+3)
        ax[i].set_ylabel(r"$\rho_{13}$", fontsize=fontsize_labels+3)

    # O-information level (Part C) ------------------------------------------ #
    t = df_oinfo["time"].values
    omega = df_oinfo["omega"]
    omega_t = df_oinfo["omega_t"]

    o1, o2, o3, o4 = np.nanpercentile(
        a=omega.values,
        q=[2.5, 25, 75, 97.5]  # CI: 50%, 95%
    )

    # Colour map
    t_points = len(t)
    line_cmap = colormaps["jet"].resampled(t_points)
    line_colors = [colors.to_hex(line_cmap(k)) for k in range(t_points)]

    # Constant case
    if omega_t.round(8).dropna().unique().shape[0] == 1:
        m = "$\\star$"
        # Theoretical level
        ax[2].plot(
            t,
            omega_t,
            label="Theoretical",
            color="#FF7B00",
            ls="solid",
            lw=1.5,
            marker=m,
            ms=5.0
        )

        # Empirical values
        ax[2].plot(
            t,
            omega.values,
            label="Simulated data",
            color="#004B87",
            marker="o",
            ls="",
            ms=3.0
        )
        ax[2].plot(
            t,
            np.repeat(omega.mean(), t_points),
            color="#004B87",
            ls="--",
            lw=1
        )

        # # Confidence interval - 50%
        # ax[2].fill_between(
        #     t,
        #     o2,
        #     o3,
        #     label="CI - $50\\%$",
        #     color="#004B87",
        #     alpha=0.22
        # )

        # Confidence interval - 95%
        ax[2].fill_between(
            t,
            o1,
            o4,
            label="CI - $95\\%$",
            color="#004B87",
            alpha=0.17
        )
        ax[2].set_xlim(np.min(t), np.max(t))

        # Show theoretical point in correlation space
        if z_value > 0:  # Right
            ax[1].plot(rho_12, rho_13, marker=m, color="#FF7B00", ms=11)
        else:  # Left
            ax[0].plot(rho_12, rho_13, marker=m, color="#FF7B00", ms=11)

    # Non-constant case
    else:
        # Empirical values
        for k in range(t_points):
            ax[2].plot(
                t[k],
                omega.values[k],
                color=line_colors[k],
                marker="o",
                ls="",
                ms=2.0
            )

    title = "({}) O-information $\\Omega(t)$".format(chr(97 + 2))
    ax[2].set_xlabel("$t$", fontsize=fontsize_labels)
    ax[2].set_ylabel("$\\Omega(t)$", fontsize=fontsize_labels+3)
    ax[2].set_title(title, loc="left", y=1.005, fontsize=fontsize_labels)
    ax[2].legend(
        ncols=2,
        fancybox=True,
        shadow=True,
        fontsize=fontsize_labels-3.5
    )

    # General options ------------------------------------------------------- #
    for ax_ in ax:
        if ax_ == ax_3:
            ax_.xaxis.set_major_locator(mtick.MaxNLocator(10))
            ax_.xaxis.set_minor_locator(mtick.MaxNLocator(50))
            ax_.yaxis.set_major_locator(mtick.MaxNLocator(5))
            ax_.yaxis.set_minor_locator(mtick.MaxNLocator(25))
        else:
            ax_.xaxis.set_major_locator(mtick.MaxNLocator(nx_breaks))
            ax_.xaxis.set_minor_locator(mtick.MaxNLocator(5 * nx_breaks))
            ax_.yaxis.set_major_locator(mtick.MaxNLocator(ny_breaks))
            ax_.yaxis.set_minor_locator(mtick.MaxNLocator(5 * ny_breaks))

        # ax_.tick_params(axis="x", labelrotation=90)
        ax_.tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            labelsize=fontsize_labels,
            length=8
        )
        ax_.tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            labelsize=fontsize_labels,
            length=4
        )

    # Place layout first, then add fixed-position colorbars subplotss
    plt.tight_layout(rect=[0, 0, 0.90, 1])

    # Create two fixed cbar axes on the right: [left, bottom, width, height]
    cax1 = fig.add_axes([0.91, 0.12, 0.02, 0.30])  # lower bar (positive scale)
    cax2 = fig.add_axes([0.91, 0.46, 0.02, 0.30])  # upper bar (negative scale)

    # Shared colorbar for positive values only
    sm_1 = cm.ScalarMappable(
        norm=Normalize(vmin=0.0, vmax=global_max),
        cmap=positive_cmap
    )
    sm_1.set_array([])
    cbar_1 = fig.colorbar(sm_1, cax=cax1)  # <- use cax, not ax/shrink
    cbar_1.set_label(
        r"Redundancy ($\Omega>0$)",
        rotation=90,
        fontsize=fontsize_labels+2
    )

    # Shared colorbar for non-positive values only
    sm_2 = cm.ScalarMappable(
        norm=Normalize(vmin=global_min, vmax=0.0),
        cmap=negative_cmap
    )
    sm_2.set_array([])
    cbar_2 = fig.colorbar(sm_2, cax=cax2)  # <- use cax, not ax/shrink
    cbar_2.set_label(
        r"Synergy ($\Omega<0$)",
        rotation=90,
        fontsize=fontsize_labels+2
    )

    plt.close()

    return fig, ax


# Standardize deterministic HoI labels ----
def format_m_string(s: str, tol: float = 1e-12) -> str:
    r"""
    Transform a string like 'm1_-0.6_m2_0_m3_0.2' into a LaTeX-like format:
        '$m_{1}=-0.6\; m_{3}=0.2$'

    Drops any $m_{i}$ term whose value is numerically zero ($|m_i| <= tol$).

    Parameters
    ----------
    s : str
        String of the form 'm1_val1_m2_val2_m3_val3'
    tol : float
        Numerical tolerance to treat small values as zero (default 1e-12)

    Returns:
    --------
    str
        Label as LaTeX string
    """
    # Find all m<number>_<value> pairs
    pairs = re.findall(
        r"m(\d+)_([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)",
        s
    )

    formatted_terms = []
    for i, v in pairs:
        val = float(v)
        if abs(val) > tol:  # keep only nonzero terms
            formatted_terms.append(f"m_{{{i}}}={v}")

    if not formatted_terms:
        return "$PNCT$"  # fallback if all are zero

    label = "$" + "\\; ".join(formatted_terms) + "$"
    return label


# Marker chooser for deterministic HoI labels ----
def marker_for_mlabel(s: str, tol: float = 1e-12) -> str:
    r"""
    Map combinations like 'm1_..._m2_..._m3_...' -> distinct markers. Uses
    presence of the keys regardless of the numeric values (zeros will be
    dropped by format_m_string).

    Parameters
    ----------
    s : str
        String of the form 'm1_val1_m2_val2_m3_val3'
    tol : float
        Numerical tolerance to treat small values as zero (default 1e-12)

    Returns:
    --------
    str
        Map for m's label markers
    """
    # Find all m<number>_<value> pairs
    pairs = re.findall(
        r"m(\d+)_([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)",
        s
    )

    lbl = []
    for i, v in pairs:
        val = float(v)
        if abs(val) > tol:  # keep only nonzero terms
            lbl.append(f"m{i}")

    # Map labels to markers
    present = tuple(sorted({k for k in ("m1", "m2", "m3") if k in lbl}))
    table = {
        ("m1",): "o",
        ("m2",): "^",
        ("m3",): "*",
        ("m1", "m2"): "s",
        ("m1", "m3"): "v",
        ("m2", "m3"): "P",
        ("m1", "m2", "m3"): "D",
    }
    return table.get(present, "o")


def dedupe_and_sort(handles, labels):
    """
    Remove duplicate labels while preserving the first occurrence, then sort
    (handle, label) pairs alphabetically by label.
    """
    # 1. Dedupe while preserving order
    seen = set()
    unique = []
    for h, l in zip(handles, labels):
        if l not in seen:
            unique.append((h, l))
            seen.add(l)

    # 2. Sort alphabetically by label
    unique_sorted = sorted(unique, key=lambda x: x[1].lower())

    # 3. Unpack handles and labels back
    new_handles = [h for h, l in unique_sorted]
    new_labels = [l for h, l in unique_sorted]

    return new_handles, new_labels


# Figure 2: Plot simulated O-information and correlation coefficients ----
def plot_simulated_oinfo(
    df_oinfo: pd.DataFrame,
    positive_labels: tuple,
    negative_labels: tuple,
    width: float = 12,
    height: float = 28,
    fontsize_labels: float = 13.5,
    fontsize_legend: float = 11.5,
    nx_breaks: int = 10,
    ny_breaks: int = 10,
    usetex: bool = False,
    ls: tuple = ["", "--"],
    threshold: tuple = [3.2, 5e-2],
):
    r"""
    Plot the O-information of an instantatenous noisy triplet interaction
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
    covariance matrix. Furthermore, the elements of covariance matrix and
    minors are plotted.

    Parameters:
    -----------
    df_oinfo : pd.DataFrame
        DataFrame with the O-information value:
            - time: Time of the simulated data filtered at tau.
            - omega: O-information of the simulated data estimated with the HoI
            library.
            - omega_t: Theoretical O-information of the noisy triplet
            interaction without drift for the given sequence (marginal or joint
            distribution).
    positive_labels : tuple
        Labels with positive m's for non-zero drift vector
    negative_labels : tuple
        Labels with negative m's for non-zero drift vector
    width : int
        Width of final plot (default value 12)
    height : int
        Height of final plot (default value 28)
    fontsize_labels : float
        Font size in axis labels (default value 13.5)
    fontsize_legend : float
        Font size in legend (default value 11.5)
    nx_breaks : int
        Number of divisions in x-axis (default value 10)
    ny_breaks : int
        Number of divisions in y-axis (default value 10)
    usetex : bool
        Use LaTeX for renderized plots (default value False)
    ls : tuple
        Linestyle for the positive and negative plots (default value is
        ['', '--'])
    threshold: float
        Threshold values for x-axis and y-axis for the linear behavior in the
        logarithmic scale (default value [3.2, 5e-2])

    Returns:
    --------
    fig
        Figure of the theoretical temporal evolution of the O-information.
    ax
        Axes of the theoretical temporal evolution of the O-information to add
        more plots.
    """

    # Initialize Plot data
    rcParams.update({
        "font.family": "serif",
        "text.usetex": usetex,
        "pgf.rcfonts": False,
        "text.latex.preamble": r"\usepackage{amsmath}"
    })

    # Create figure
    fig = plt.figure(figsize=(width, height))  # Width x Height
    gs = gridspec.GridSpec(
        nrows=2,
        ncols=1,
        figure=fig,
        # wspace=0.26,
        # hspace=0.01,
        # left=0.01,
        # right=0.99,
        width_ratios=[1],  # ncols
        height_ratios=[1 / 2, 1 / 2]  # nrows
    )
    color_map = {
        "$m_{1}=-0.5$": "#F9A3A3",
        "$m_{1}=-0.25$": "#EF5A5A",
        "$m_{1}=0.25$": "#C62828",
        "$m_{1}=0.5$": "#8B0000",
        "$m_{2}=-0.5$": "#76D7EA",
        "$m_{2}=-0.25$": "#00ACC1",
        "$m_{2}=0.25$": "#0077BE",
        "$m_{2}=0.5$": "#004B87",
        "$m_{3}=-0.5$": "#A8E063",
        "$m_{3}=-0.25$": "#66BB6A",
        "$m_{3}=0.25$": "#2E7D32",
        "$m_{3}=0.5$": "#145A32"
    }

    # Main subplot O-information
    ax_1 = fig.add_subplot(gs[0, 0])  # Positive m's
    ax_2 = fig.add_subplot(gs[1, 0])  # Negative m's
    ax = [ax_1, ax_2]

    mask = df_oinfo["label"].isin(positive_labels + negative_labels)
    df_plot = df_oinfo[mask]
    labels_hoi = df_plot["label"].unique()
    color_t = "black"  # Solely-coupled-environment triplet (SCET)
    label_t = "$m \\! \\left( \\boldsymbol{z} \\right) \\! = \\! 0$"
    for l_hoi in labels_hoi:
        mask_hoi = (df_plot["label"] == l_hoi)
        subset = df_plot[mask_hoi]
        t = subset["time"].values
        o_info_ = subset["omega"].values
        o_info_t = subset["omega_t"].values

        ms = marker_for_mlabel(s=l_hoi)
        label_s = format_m_string(s=l_hoi)

        k = 0 if l_hoi in positive_labels else 1
        if label_s in color_map.keys():
            c = color_map[label_s]
            ax[k].plot(
                t,
                o_info_,
                label=label_s,
                marker=ms,
                c=c,
                ls=ls[k],
                lw=1,
                ms=4.0
            )

        else:
            ax[k].plot(
                t,
                o_info_,
                label=label_s,
                marker=ms,
                ls=ls[k],
                lw=1,
                ms=4.0
            )

    # Theoretical plots
    for i in range(2):
        ax[i].plot(
            t,
            o_info_t,
            label=label_t,
            c=color_t,
            ls="solid",
            marker="$\\star$",
            ms=4.0,
            lw=1.5
        )

    ax[1].axhline(y=0, c="black", ls="--", lw=1)  # Synergy-Redundant
    x_titles = ["$t$", "$t$"]
    y_titles = ["$\\Omega(t)$", "$\\Omega(t)$"]
    # titles = [
    #     "O-information $\\Omega(t)$ - Positive drift",
    #     "O-information $\\Omega(t)$ - Negative drift"
    # ]

    # handles, labels = [], []
    for i in range(2):
        title = "({})".format(chr(97 + i))
        ax[i].set_xlabel(x_titles[i], fontsize=fontsize_labels+3)
        ax[i].set_ylabel(y_titles[i], fontsize=fontsize_labels+3)
        ax[i].set_title(title, loc="left", y=1.005, fontsize=fontsize_labels)
        ax[i].xaxis.set_major_locator(mtick.MaxNLocator(nx_breaks))
        ax[i].xaxis.set_minor_locator(mtick.MaxNLocator(5 * nx_breaks))
        ax[i].yaxis.set_major_locator(mtick.MaxNLocator(ny_breaks))
        ax[i].yaxis.set_minor_locator(mtick.MaxNLocator(5 * ny_breaks))
        # ax[i].tick_params(axis="x", labelrotation=90)

        ax[i].tick_params(
            which="major",
            direction="in",
            top=True,
            right=True,
            labelsize=fontsize_labels,
            length=12
        )
        ax[i].tick_params(
            which="minor",
            direction="in",
            top=True,
            right=True,
            labelsize=fontsize_labels,
            length=6
        )
        ax[i].set_xlim(np.min(t), np.max(t))
        ax[i].legend(
            fancybox=True,
            shadow=True,
            fontsize=fontsize_legend
        )
        # handles_, labels_ = ax[i].get_legend_handles_labels()
        # handles += handles_
        # labels += labels_

    # Limits, legends and scales
    ax[1].set_xlim(np.min(t), threshold[0])

    # Shared legend only in the top 10% (stays outside tight_layout)
    # handles, labels = dedupe_and_sort(handles, labels)
    # fig.legend(
    #     handles,
    #     labels,
    #     loc="upper center",
    #     fontsize=fontsize_legend,
    #     ncol=len(handles),   # len(positive_labels)+1,
    #     frameon=False,       # removes box/frame
    #     handletextpad=0.07,  # reduce space between marker and text
    #     columnspacing=0.53,  # reduce space between legend columns
    #     borderpad=0.05       # reduce internal padding
    # )

    ax[1].set_yscale(
        "symlog",
        subs=[2, 3, 4, 5, 6, 7, 8, 9],
        linthresh=threshold[1]
    )
    ax[1].fill_between(
        t,
        y1=-0.5*threshold[1],
        y2=0.5*threshold[1],
        facecolor="gray",
        alpha=0.00
    )

    # Place layout first, then add fixed-position colorbars subplotss
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.close()

    return fig, ax


# Figure 3: Plot simulated O-information with m=0 ----
def plot_simulated_oinfo_noise(
    df_oinfo: pd.DataFrame,
    width: float = 12,
    height: float = 28,
    fontsize_labels: float = 13.5,
    fontsize_legend: float = 11.5,
    nx_breaks: int = 10,
    ny_breaks: int = 10,
    fancy_legend: bool = False,
    usetex: bool = False
):
    r"""
    Plot the O-information of an instantatenous noisy triplet interaction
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
    covariance matrix. Furthermore, the elements of covariance matrix and
    minors are plotted.

    Parameters:
    -----------
    df_oinfo : pd.DataFrame
        DataFrame with the O-information value:
            - time: Time of the simulated data filtered at tau.
            - omega: O-information of the simulated data estimated with the HoI
            library.
            - omega_t: Theoretical O-information of the noisy triplet
            interaction without drift for the given sequence (marginal or joint
            distribution).
    width : int
        Width of final plot (default value 12)
    height : int
        Height of final plot (default value 28)
    fontsize_labels : float
        Font size in axis labels (default value 13.5)
    fontsize_legend : float
        Font size in legend (default value 11.5)
    nx_breaks : int
        Number of divisions in x-axis (default value 10)
    ny_breaks : int
        Number of divisions in y-axis (default value 10)
    fancy_legend : bool
        Fancy legend output (default value False)
    usetex : bool
        Use LaTeX for renderized plots (default value False)

    Returns:
    --------
    fig
        Figure of the theoretical temporal evolution of the O-information.
    ax_1
        Axes of the theoretical temporal evolution of the O-information to add
        more plots.
    """
    # Initialize Plot data
    rcParams.update({
        "font.family": "serif",
        "text.usetex": usetex,
        "pgf.rcfonts": False
    })

    # Create figure
    fig = plt.figure(figsize=(width, height))  # Width x Height
    gs = gridspec.GridSpec(
        nrows=1,
        ncols=1,
        figure=fig,
        # wspace=0.26,
        # hspace=0.01,
        # left=0.01,
        # right=0.99,
        width_ratios=[1],  # ncols
        height_ratios=[1]  # nrows
    )

    # Main subplot in the lower half (right corner)
    # y = df_oinfo[~df_oinfo["omega_t"].isna()]["omega"].values
    # yt = df_oinfo[~df_oinfo["omega_t"].isna()]["omega_t"].values
    # label = "O-information $\\Omega(t)$"
    # r2 = 100 * mf.estimate_coefficient_of_determination(y=y, y_fitted=yt)
    # mae = mf.estimate_p_norm(x=y, y=yt, p=1) / len(y)
    # title = "({}) {}, $R^{{2}}={}\\%$, $MAE=$ {}".format(
    #     chr(97),
    #     label,
    #     np.round(r2, 2),
    #     mf.define_sci_notation_latex(number=mae, significant_figures=2)
    # )

    scale = 1000
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(
        df_oinfo["time"],
        df_oinfo["omega"]*scale,
        label="Simulated data",
        color="#8B0000",
        marker="o",
        ls="",
        lw=0.5,
        ms=6
    )
    ax.plot(
        df_oinfo["time"],
        df_oinfo["omega_t"]*scale,
        label="Theoretical",
        color="#145A32",
        ls="solid",
        lw=3
    )

    ax.axhline(y=0, c="black", ls="--", lw=1)  # Synergy-Redundant
    ax.set_xlabel("$t$", fontsize=fontsize_labels+3)
    ax.set_ylabel(
        "$\\Omega(t) \\; [\\times 10^{{-3}}]$",
        fontsize=fontsize_labels+3
    )
    # ax.set_title(title, loc="left", y=1.005, fontsize=fontsize_labels)
    ax.legend(
        fancybox=fancy_legend,
        shadow=True,
        fontsize=fontsize_legend
    )
    ax.tick_params(
        which="major",
        direction="in",
        top=True,
        right=True,
        labelsize=fontsize_labels,
        length=12
    )
    ax.tick_params(
        which="minor",
        direction="in",
        top=True,
        right=True,
        labelsize=fontsize_labels,
        length=6
    )
    ax.xaxis.set_major_locator(mtick.MaxNLocator(nx_breaks))
    ax.xaxis.set_minor_locator(mtick.MaxNLocator(5 * nx_breaks))
    ax.yaxis.set_major_locator(mtick.MaxNLocator(ny_breaks))
    ax.yaxis.set_minor_locator(mtick.MaxNLocator(5 * ny_breaks))
    # ax.tick_params(axis="x", labelrotation=90)

    # Place layout first, then add fixed-position colorbars subplotss
    plt.tight_layout()
    plt.close()

    return fig, ax
