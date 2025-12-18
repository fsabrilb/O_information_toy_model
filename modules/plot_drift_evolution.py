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
import matplotlib.pyplot as plt  # type: ignore
import matplotlib.ticker as mtick  # type: ignore
import matplotlib.gridspec as gridspec  # type: ignore


from matplotlib import rcParams  # type: ignore
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas  # type: ignore # noqa: 501

# Global options ----
warnings.filterwarnings("ignore")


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
        return "$m \\! \\left( \\boldsymbol{z} \\right) \\! = \\! 0$"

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


# Plot moments method for non-drift case ----
def plot_moments_method(
    df_moments: pd.DataFrame,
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
    Plot the evolution of the different moments of the mean and covariance
    matrix of an instantatenous noisy triplet interaction with drift
    vector where

    .. math::

        f_{2}(t) &= \Phi(t, \alpha_{1}, \beta_{1}, \gamma_{1}, \varphi_{1}) \\
        f_{3}(t) &= \Phi(t, \alpha_{2}, \beta_{2}, \gamma_{2}, \varphi_{2})

    with $\alpha_{i}\geq0$, $\beta_{i}\geq0$, $\gamma_{i}\geq0$, and
    $\varphi_{i}=k_{i}\sigma_{1}$, with $k_{i}\in[0,1]$ for all $i\in\{1, 2\}$.
    Also, $\sigma_{j}\geq0$, for all $j\in\{1, 2, 3\}$.

    Parameters:
    -----------
    df_moments : pd.DataFrame
        DataFrame with the computed means and second moments:
            - time: Time of the simulated data filtered at tau.
            - parameter: Name given to the parameters. For instance,
            ['mean_1', ..., 'mean_3', 'cov_11', 'cov_12', ..., 'cov_33'].
            - value: Expectation value for the respective parameter for psi
            (simulated data).
            - value_t: Expectation value for the respective parameter for psi_t
            (theoretical approach).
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
        Figure of the theoretical temporal evolution of the mean and the
        covariance matrix elements.
    axes
        Axes of the theoretical temporal evolution of the mean and the
        covariance matrix elements to add more plots.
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
        nrows=3,
        ncols=3,
        figure=fig,
        width_ratios=[1, 1, 1],  # ncols
        height_ratios=[1, 1, 1]  # nrows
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

    # Plot of covariance elements
    dicc_plot = {
        "mean_1": ["$M_{{1}}(t)$", [0, 0], "symlog"],
        "mean_2": ["$M_{{2}}(t)$", [0, 1], "linear"],
        "mean_3": ["$M_{{3}}(t)$", [0, 2], "linear"],
        "cov_11": ["$C_{{11}}(t)$", [1, 0], "log"],
        "cov_22": ["$C_{{22}}(t)$", [1, 1], "linear"],
        "cov_33": ["$C_{{33}}(t)$", [1, 2], "linear"],
        "cov_12": ["$C_{{12}}(t)$", [2, 0], "symlog"],
        "cov_13": ["$C_{{13}}(t)$", [2, 1], "symlog"],
        "cov_23": ["$C_{{23}}(t)$", [2, 2], "linear"]
    }

    axes = []
    for m, (label, position, y_scale) in dicc_plot.items():
        row, col = position[0], position[1]
        mask = (df_moments["parameter"] == m)
        if df_moments[mask].empty:
            continue

        # Plot values
        ax = fig.add_subplot(gs[row, col])
        label_t = "$m \\! \\left( \\boldsymbol{z} \\right) \\! = \\! 0$"
        if "label" in df_moments.columns:
            labels_hoi = df_moments["label"].unique()
            color_t = "black"
            for l_hoi in labels_hoi:
                mask_hoi = ((mask) & (df_moments["label"] == l_hoi))
                subset = df_moments[mask_hoi]
                t = subset["time"].values
                y = subset["value"].values
                yt = subset["value_t"].values
                label_s = format_m_string(s=l_hoi)
                ms = marker_for_mlabel(s=l_hoi)
                title = "({}) {}".format(chr(col + 3 * row + 97), label)

                if label_s in color_map.keys():
                    c = color_map[label_s]
                    ax.plot(t, y, label=label_s, marker=ms, c=c, ls="", lw=0.5, ms=7.0)  # noqa: 501
                else:
                    ax.plot(t, y, label=label_s, marker=ms, ls="", lw=0.5, ms=7.0)  # noqa: 501
        else:
            color_t = "green"
            subset = df_moments[mask]
            t = subset["time"].values
            y = subset["value"].values
            yt = subset["value_t"].values
            label_s = "Simulated data"
            title = "({}) {}".format(chr(col + 3 * row + 97), label)

            ax.plot(
                t,
                y,
                label=label_s,
                color="red",
                marker="o",
                ls="",
                lw=0.5,
                ms=7.0
            )

        ax.plot(
            t,
            yt,
            label=label_t,
            color=color_t,
            ls="-",
            lw=2.5
        )

        ax.set_xlabel("Time $(t)$", fontsize=fontsize_labels)
        ax.set_ylabel(label, fontsize=fontsize_labels)
        ax.set_title(title, loc="left", y=1.005, fontsize=fontsize_labels)

        if m == "mean_3":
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
        ax.xaxis.set_minor_locator(mtick.MaxNLocator(4 * nx_breaks))
        ax.yaxis.set_major_locator(mtick.MaxNLocator(ny_breaks))
        ax.yaxis.set_minor_locator(mtick.MaxNLocator(5 * ny_breaks))
        ax.tick_params(axis="x", labelrotation=90)
        if y_scale == "symlog":
            ax.set_yscale(
                y_scale,
                subs=[2, 3, 4, 5, 6, 7, 8, 9],
                linthresh=1e-3
            )
        elif y_scale == "log":
            ax.set_yscale(
                y_scale,
                subs=[2, 3, 4, 5, 6, 7, 8, 9]
            )
        # ax.set_ylim(np.nanmin(yt), np.nanmax(yt))

        axes.append(ax)

    plt.tight_layout()
    plt.close()

    # Create figure - Correlation coefficients ------------------------------ #
    fig_2 = plt.figure(figsize=(width, height // 2))  # Width x Height
    gs = gridspec.GridSpec(
        nrows=2,
        ncols=3,
        figure=fig,
        width_ratios=[1, 1, 1],  # ncols
        height_ratios=[1, 1]  # nrows
    )

    # Plot of covariance elements
    dicc_plot_2 = {
        "rho_12": ["$\\rho_{{12}}(t)$", [0], "linear"],
        "rho_13": ["$\\rho_{{13}}(t)$", [1], "linear"],
        "rho_23": ["$\\rho_{{23}}(t)$", [2], "linear"]
    }

    axes_2 = []
    for m, (label, position, y_scale) in dicc_plot_2.items():
        col = position[0]
        mask = (df_moments["parameter"] == m)
        if df_moments[mask].empty:
            continue

        # Plot values
        ax = fig_2.add_subplot(gs[0, col])
        label_t = "$m \\! \\left( \\boldsymbol{z} \\right) \\! = \\! 0$"
        if "label" in df_moments.columns:
            labels_hoi = df_moments["label"].unique()
            color_t = "black"
            for l_hoi in labels_hoi:
                mask_hoi = ((mask) & (df_moments["label"] == l_hoi))
                subset = df_moments[mask_hoi]
                t = subset["time"].values
                y = subset["value"].values
                yt = subset["value_t"].values
                label_s = format_m_string(s=l_hoi)
                ms = marker_for_mlabel(s=l_hoi)
                title = "({})".format(chr(col + 97))

                if label_s in color_map.keys():
                    c = color_map[label_s]
                    ax.plot(t, y, label=label_s, marker=ms, c=c, ls="", lw=0.5, ms=7.0)  # noqa: 501
                else:
                    ax.plot(t, y, label=label_s, marker=ms, ls="", lw=0.5, ms=7.0)  # noqa: 501
        else:
            color_t = "green"
            subset = df_moments[mask]
            t = subset["time"].values
            y = subset["value"].values
            yt = subset["value_t"].values
            label_s = "Simulated data"
            title = "({}) {}".format(chr(col + 97), label)

            ax.plot(
                t,
                y,
                label=label_s,
                color="red",
                marker="o",
                ls="",
                lw=0.5,
                ms=7.0
            )

        ax.plot(
            t,
            yt,
            label=label_t,
            color=color_t,
            ls="-",
            lw=2.5
        )

        ax.set_xlabel("$t$", fontsize=fontsize_labels+3)
        ax.set_ylabel(label, fontsize=fontsize_labels+3)
        ax.set_title(title, loc="left", y=1.005, fontsize=fontsize_labels)

        if m == "rho_23":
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
        ax.xaxis.set_minor_locator(mtick.MaxNLocator(4 * nx_breaks))
        ax.yaxis.set_major_locator(mtick.MaxNLocator(ny_breaks))
        ax.yaxis.set_minor_locator(mtick.MaxNLocator(5 * ny_breaks))
        # ax.tick_params(axis="x", labelrotation=90)
        if y_scale == "symlog":
            ax.set_yscale(
                y_scale,
                subs=[2, 3, 4, 5, 6, 7, 8, 9],
                linthresh=1e-3
            )
        elif y_scale == "log":
            ax.set_yscale(
                y_scale,
                subs=[2, 3, 4, 5, 6, 7, 8, 9]
            )
        # ax.set_ylim(np.nanmin(yt), np.nanmax(yt))

        axes_2.append(ax)

    # Main subplot in the lower half (Sign of the O-information functional)
    def g_func(rho_12, rho_13, rho_23):
        s1 = 2 * rho_12 * rho_13 * rho_23
        s2 = rho_12 * rho_12 * rho_13 * rho_13
        s3 = rho_12 * rho_12 * rho_23 * rho_23
        s4 = rho_13 * rho_13 * rho_23 * rho_23
        s5 = np.power(rho_12 * rho_13 * rho_23, 2)
        return s1 - s2 - s3 - s4 + s5

    ax_2 = fig_2.add_subplot(gs[1, :])
    title = "(d) Sign of the O-information functional {}".format(
        "$g[\\rho_{{12}}, \\rho_{{13}}, \\rho_{{23}}]$"
    )
    if "label" in df_moments.columns:
        labels_hoi = df_moments["label"].unique()
        color_t = "black"
        for l_hoi in labels_hoi:
            mask = (df_moments["label"] == l_hoi)
            mask_1 = ((mask) & (df_moments["parameter"] == "rho_12"))
            mask_2 = ((mask) & (df_moments["parameter"] == "rho_13"))
            mask_3 = ((mask) & (df_moments["parameter"] == "rho_23"))

            df_1 = df_moments[mask_1]
            df_2 = df_moments[mask_2]
            df_3 = df_moments[mask_3]

            t = df_1["time"].values
            y = g_func(
                rho_12=df_1["value"].values,
                rho_13=df_2["value"].values,
                rho_23=df_3["value"].values
            )
            yt = g_func(
                rho_12=df_1["value_t"].values,
                rho_13=df_2["value_t"].values,
                rho_23=df_3["value_t"].values
            )

            label_s = format_m_string(s=l_hoi)
            ms = marker_for_mlabel(s=l_hoi)

            if label_s in color_map.keys():
                c = color_map[label_s]
                ax_2.plot(t, y, label=label_s, marker=ms, c=c, ls="", lw=0.5, ms=7.0)  # noqa: 501
            else:
                ax_2.plot(t, y, label=label_s, marker=ms, ls="", lw=0.5, ms=7.0)  # noqa: 501

    ax_2.plot(
        t,
        yt,
        label="$m \\! \\left( \\boldsymbol{z} \\right) \\! = \\! 0$",
        color=color_t,
        ls="-",
        lw=2.5
    )
    ax_2.axhline(y=0, c="black", ls="--", lw=2)

    ax_2.set_xlabel("$t$", fontsize=fontsize_labels+3)
    ax_2.set_ylabel(
        "$g[\\rho_{{12}}, \\rho_{{13}}, \\rho_{{23}}]$",
        fontsize=fontsize_labels+3
    )
    ax_2.set_title("(d)", loc="left", y=1.005, fontsize=fontsize_labels)
    ax_2.tick_params(
        which="major",
        direction="in",
        top=True,
        right=True,
        labelsize=fontsize_labels,
        length=12
    )
    ax_2.tick_params(
        which="minor",
        direction="in",
        top=True,
        right=True,
        labelsize=fontsize_labels,
        length=6
    )
    ax_2.xaxis.set_major_locator(mtick.MaxNLocator(nx_breaks))
    ax_2.xaxis.set_minor_locator(mtick.MaxNLocator(5 * nx_breaks))
    ax_2.yaxis.set_major_locator(mtick.MaxNLocator(ny_breaks))
    ax_2.yaxis.set_minor_locator(mtick.MaxNLocator(5 * ny_breaks))
    # ax_2.tick_params(axis="x", labelrotation=90)
    ax_2.set_xlim(np.nanmin(t), np.nanmax(t))
    axes_2.append(ax_2)

    plt.tight_layout()
    plt.close()

    return fig, axes, fig_2, axes_2


# Plot simulated O-information for non-drift case ----
def plot_simulated_oinfo(
    df_oinfo: pd.DataFrame,
    width: float = 12,
    height: float = 28,
    fontsize_labels: float = 13.5,
    fontsize_legend: float = 11.5,
    nx_breaks: int = 10,
    ny_breaks: int = 10,
    fancy_legend: bool = False,
    usetex: bool = False,
    ls: str = ""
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
    ls : str
        Linestyle for the plots (default value is '')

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
        ncols=3,
        figure=fig,
        width_ratios=[1, 1, 1],  # ncols
        height_ratios=[1]  # nrows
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

    # Main subplot in the lower half (right corner)
    label = "O-information $\\Omega(t)$"
    title = "({}) {}".format(chr(97), label)

    ax_1 = fig.add_subplot(gs[0, :])
    if "label" in df_oinfo.columns:
        labels_hoi = df_oinfo["label"].unique()
        color_t = "black"
        for l_hoi in labels_hoi:
            mask_hoi = (df_oinfo["label"] == l_hoi)
            subset = df_oinfo[mask_hoi]
            t = subset["time"].values
            y = subset["omega"].values
            yt = subset["omega_t"].values
            label_s = format_m_string(s=l_hoi)
            label_t = "$m \\! \\left( \\boldsymbol{z} \\right) \\! = \\! 0$"
            ms = marker_for_mlabel(s=l_hoi)

            if label_s in color_map.keys():
                c = color_map[label_s]
                ax_1.plot(t, y, label=label_s, marker=ms, c=c, ls=ls, lw=2, ms=9.0)  # noqa: 501
            else:
                ax_1.plot(t, y, label=label_s, marker=ms, ls=ls, lw=2, ms=9.0)  # noqa: 501

    else:
        color_t = "green"
        subset = df_oinfo
        t = subset["time"].values
        y = subset["omega"].values
        yt = subset["omega_t"].values
        label_s = "Simulated data"
        label_t = "$m \\! \\left( \\boldsymbol{z} \\right) \\! = \\! 0$"

        ax_1.plot(
            t,
            y,
            label=label_s,
            color="red",
            marker="o",
            ls="-",
            lw=0.5,
            ms=9.0
        )

    ax_1.plot(
        t,
        yt,
        label=label_t,
        color=color_t,
        ls="solid",
        lw=3
    )

    ax_1.axhline(y=0, c="black", ls="--", lw=3)
    ax_1.set_xlabel("Time $(t)$", fontsize=fontsize_labels)
    ax_1.set_ylabel("$\\Omega(t)$", fontsize=fontsize_labels)
    ax_1.set_title(title, loc="left", y=1.005, fontsize=fontsize_labels)
    ax_1.legend(
        fancybox=fancy_legend,
        shadow=True,
        fontsize=fontsize_legend
    )
    ax_1.tick_params(
        which="major",
        direction="in",
        top=True,
        right=True,
        labelsize=fontsize_labels,
        length=12
    )
    ax_1.tick_params(
        which="minor",
        direction="in",
        top=True,
        right=True,
        labelsize=fontsize_labels,
        length=6
    )
    ax_1.xaxis.set_major_locator(mtick.MaxNLocator(nx_breaks))
    ax_1.xaxis.set_minor_locator(mtick.MaxNLocator(4 * nx_breaks))
    ax_1.yaxis.set_major_locator(mtick.MaxNLocator(ny_breaks))
    ax_1.yaxis.set_minor_locator(mtick.MaxNLocator(5 * ny_breaks))
    ax_1.tick_params(axis="x", labelrotation=90)

    plt.tight_layout()
    plt.close()

    return fig, ax_1
