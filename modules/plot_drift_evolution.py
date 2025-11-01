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
import matplotlib.animation as animation  # type: ignore


from matplotlib import cm  # type: ignore
from matplotlib import rcParams  # type: ignore
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas  # type: ignore # noqa: 501
# plt.rcParams['animation.ffmpeg_path'] = r"C:\ffmpeg\bin\ffmpeg.exe"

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
        return "$NTI$"  # fallback if all are zero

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
        "pgf.rcfonts": False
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
        "$m_{1}=-0.6$": "#F9A3A3",
        "$m_{1}=-0.2$": "#EF5A5A",
        "$m_{1}=0.2$": "#C62828",
        "$m_{1}=0.6$": "#8B0000",
        "$m_{2}=-0.6$": "#76D7EA",
        "$m_{2}=-0.2$": "#00ACC1",
        "$m_{2}=0.2$": "#0077BE",
        "$m_{2}=0.6$": "#004B87",
        "$m_{3}=-0.6$": "#A8E063",
        "$m_{3}=-0.2$": "#66BB6A",
        "$m_{3}=0.2$": "#2E7D32",
        "$m_{3}=0.6$": "#145A32"
    }

    # Plot of covariance elements
    dicc_plot = {
        "mean_1": ["$M_{{1}}(t)$", [0, 0], "symlog"],
        "mean_2": ["$M_{{2}}(t)$", [0, 1], "linear"],
        "mean_3": ["$M_{{3}}(t)$", [0, 2], "linear"],
        "cov_11": ["$d_{{1}}(t)$", [1, 0], "log"],
        "cov_22": ["$d_{{2}}(t)$", [1, 1], "linear"],
        "cov_33": ["$d_{{3}}(t)$", [1, 2], "linear"],
        "cov_12": ["$d_{{4}}(t)$", [2, 0], "symlog"],
        "cov_13": ["$d_{{5}}(t)$", [2, 1], "symlog"],
        "cov_23": ["$d_{{6}}(t)$", [2, 2], "linear"]
    }

    axes = []
    for m, (label, position, y_scale) in dicc_plot.items():
        row, col = position[0], position[1]
        mask = (df_moments["parameter"] == m)
        if df_moments[mask].empty:
            continue

        # Plot values
        ax = fig.add_subplot(gs[row, col])
        label_t = "NTI"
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

    return fig, axes


# Plot simulated Probability Density Function (PDF) ----
def plot_simulated_pdf(
    df_binned: pd.DataFrame,
    t: float,
    width: float = 12,
    height: float = 28,
    fontsize_labels: float = 13.5,
    fontsize_legend: float = 11.5,
    nx_breaks: int = 10,
    ny_breaks: int = 10,
    fancy_legend: bool = False,
    usetex: bool = False,
    aspect: np.ndarray = [1, 1, 1]
):
    r"""
    Plot the marginal probability density functions (PDFs) of an instantatenous
    noisy triplet interaction with or (without) drift vector from the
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
    df_binned : pd.DataFrame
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
    t : np.ndarray
        Time where the PDFs plot was built (current time).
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
    aspect : np.ndarray
        Aspect ratio for the contour level curves ((de)increases for x-axis)

    Returns:
    --------
    fig
        Figure of the theoretical temporal evolution of the marginal
        probability density functions.
    axes
        Axes of the theoretical temporal evolution of the marginal probability
        density functions to add more plots.
    """

    # Initialize Plot data
    rcParams.update({
        "font.family": "serif",
        "text.usetex": usetex,
        "pgf.rcfonts": False
    })

    # Define sequences and resolution
    df = df_binned[df_binned["time"] == t]
    fig = plt.figure(figsize=(width, height))
    gs = gridspec.GridSpec(nrows=3, ncols=3, figure=fig)

    axes = []
    for seq in df["seq"].unique():
        subset = df[df["seq"] == seq]
        z1 = subset["midpoint_0"].values
        z2 = subset["midpoint_1"].values
        z3 = subset["midpoint_2"].values
        psi = subset["psi"].values
        psi_t = subset["psi_t"].values
        label = "$\\Psi_{{{}}}(z,t)$".format(seq)
        label_t = "$\\Psi_{{{}}}^{{(NTI)}}(z,t)$".format(seq)

        if seq in {"1", "2", "3"}:
            row, col = 0, int(seq) - 1
            z = {"1": z1, "2": z2, "3": z3}[seq]
            ax = fig.add_subplot(gs[row, col])
            ax.plot(
                z,
                psi,
                label=label,
                color="red",
                marker="o",
                ls="",
                lw=0.5,
                ms=4.5
            )
            ax.plot(
                z,
                psi_t,
                label=label_t,
                color="green",
                ls="solid",
                lw=3
            )
            ax.set_xlabel("$z_{{{}}}$".format(seq), fontsize=fontsize_labels)
            ax.set_ylabel(label, fontsize=fontsize_labels)
            ax.legend(fancybox=fancy_legend, fontsize=fontsize_legend)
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
            ax.tick_params(axis="x", labelrotation=90)
            axes.append(ax)

        elif seq in {"12", "13", "23"}:
            row, col = {"12": (1, 0), "13": (1, 1), "23": (1, 2)}[seq]
            x = subset["midpoint_{}".format(int(seq[0]) - 1)].values
            y = subset["midpoint_{}".format(int(seq[1]) - 1)].values
            psi_grid = psi.reshape(len(np.unique(x)), len(np.unique(y)))
            psi_grid_t = psi_t.reshape(len(np.unique(x)), len(np.unique(y)))
            X, Y = np.meshgrid(np.unique(x), np.unique(y), indexing="ij")

            # Contour plot with scale_x = aspect[col] * scale_y (Simulated)
            ax2d = fig.add_subplot(gs[row, col])
            levels = np.linspace(0, np.max(psi), 20)
            cmap = cm.get_cmap("Reds")
            cmap.set_under("black")
            norm = cm.colors.Normalize(vmin=0, vmax=np.max(psi))
            ax2d.contourf(X, Y, psi_grid, levels=levels, cmap=cmap, norm=norm)
            im = ax2d.imshow(
                psi_grid.T,
                extent=[X.min(), X.max(), Y.min(), Y.max()],
                origin="lower",
                aspect=aspect[col],
                cmap=cmap,
                norm=norm
            )
            ax2d.set_xlabel(
                "$z_{{{}}}$".format(seq[0]),
                fontsize=fontsize_labels
            )
            ax2d.set_ylabel(
                "$z_{{{}}}$".format(seq[1]),
                fontsize=fontsize_labels
            )
            ax2d.tick_params(
                which="major",
                direction="out",
                top=True,
                right=True,
                labelsize=fontsize_labels,
                length=12
            )
            ax2d.tick_params(
                which="minor",
                direction="out",
                top=True,
                right=True,
                labelsize=fontsize_labels,
                length=6
            )
            ax2d.set_aspect(1 / aspect[col])
            ax2d.xaxis.set_major_locator(mtick.MaxNLocator(nx_breaks))
            ax2d.xaxis.set_minor_locator(mtick.MaxNLocator(4 * nx_breaks))
            ax2d.yaxis.set_major_locator(mtick.MaxNLocator(ny_breaks))
            ax2d.yaxis.set_minor_locator(mtick.MaxNLocator(5 * ny_breaks))
            ax2d.tick_params(axis="x", labelrotation=90)
            axes.append(ax2d)

            cbar = fig.colorbar(im, ax=ax2d, shrink=0.8)
            cbar.set_label(label, fontsize=fontsize_labels)

            # Contour plot with scale_x = aspect[col] * scale_y (Theoretical)
            ax2d = fig.add_subplot(gs[row + 1, col])
            levels = np.linspace(0, np.max(psi_t), 20)
            cmap = cm.get_cmap("Greens")
            cmap.set_under("black")
            norm = cm.colors.Normalize(vmin=0, vmax=np.max(psi_t))
            ax2d.contourf(
                X,
                Y,
                psi_grid_t,
                levels=levels,
                cmap=cmap,
                norm=norm
            )
            im = ax2d.imshow(
                psi_grid_t.T,
                extent=[X.min(), X.max(), Y.min(), Y.max()],
                origin="lower",
                aspect=aspect[col],
                cmap=cmap,
                norm=norm
            )
            ax2d.set_xlabel(
                "$z_{{{}}}$".format(seq[0]),
                fontsize=fontsize_labels
            )
            ax2d.set_ylabel(
                "$z_{{{}}}$".format(seq[1]),
                fontsize=fontsize_labels
            )
            ax2d.tick_params(
                which="major",
                direction="out",
                top=True,
                right=True,
                labelsize=fontsize_labels,
                length=12
            )
            ax2d.tick_params(
                which="minor",
                direction="out",
                top=True,
                right=True,
                labelsize=fontsize_labels,
                length=6
            )
            ax2d.set_aspect(1 / aspect[col])
            ax2d.xaxis.set_major_locator(mtick.MaxNLocator(nx_breaks))
            ax2d.xaxis.set_minor_locator(mtick.MaxNLocator(4 * nx_breaks))
            ax2d.yaxis.set_major_locator(mtick.MaxNLocator(ny_breaks))
            ax2d.yaxis.set_minor_locator(mtick.MaxNLocator(5 * ny_breaks))
            ax2d.tick_params(axis="x", labelrotation=90)
            axes.append(ax2d)

            cbar = fig.colorbar(im, ax=ax2d, shrink=0.8)
            cbar.set_label(label_t, fontsize=fontsize_labels)

    plt.tight_layout()
    plt.close()

    return fig, axes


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
        "$m_{1}=-0.6$": "#F9A3A3",
        "$m_{1}=-0.2$": "#EF5A5A",
        "$m_{1}=0.2$": "#C62828",
        "$m_{1}=0.6$": "#8B0000",
        "$m_{2}=-0.6$": "#76D7EA",
        "$m_{2}=-0.2$": "#00ACC1",
        "$m_{2}=0.2$": "#0077BE",
        "$m_{2}=0.6$": "#004B87",
        "$m_{3}=-0.6$": "#A8E063",
        "$m_{3}=-0.2$": "#66BB6A",
        "$m_{3}=0.2$": "#2E7D32",
        "$m_{3}=0.6$": "#145A32"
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
            label_t = "NTI"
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
        label_t = "NTI"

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

    ax_1.axhline(y=0, c="black", ls="-", lw=3)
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


# Animate simulated Probability Density Function (PDF) ----
def animate_simulated_pdf(
    df_binned: pd.DataFrame,
    width: float = 12,
    height: float = 28,
    fontsize_labels: float = 13.5,
    fontsize_legend: float = 11.5,
    nx_breaks: int = 10,
    ny_breaks: int = 10,
    fancy_legend: bool = False,
    usetex: bool = False,
    aspect: np.ndarray = [1, 1, 1],
    interval: int = 500,
    fps: float = 1,
    output_path: str = "../output_files",
    output_name: str = "tm_proof"
):
    r"""
    Animate the marginal probability density functions (PDFs) of an
    instantatenous noisy triplet interaction with or (without) drift vector
    from the probability density function (PDF):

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
    df_binned : pd.DataFrame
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
    aspect : np.ndarray
        Aspect ratio for the contour level curves ((de)increases for x-axis)
    interval : int
        Movie time between frames measured in milliseconds (ms). Defualt
        value is 500
    fps : float
        Movie frame rate (per second). If not set, the frame rate from the
        animation's frame interval. Default value is 1 (1 frame per second)
    output_path : string
        Local path for outputs. Default value is "../output_files"
    output_name : string
        Name of the output animation. Default value is "tm_proof"

    Returns:
    --------
    None
    """
    # Extract times and define plot
    times = sorted(df_binned["time"].unique())

    # Initialize Plot data
    rcParams.update({
        "font.family": "serif",
        "text.usetex": usetex,
        "pgf.rcfonts": False
    })

    def fig_to_array(fig):
        canvas = FigureCanvas(fig)
        canvas.draw()
        img = np.frombuffer(canvas.tostring_rgb(), dtype=np.uint8)
        img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        plt.close(fig)  # Close to avoid displaying static figures
        return img

    frames = []
    for t in times:
        # Define sequences and resolution
        df = df_binned[df_binned["time"] == t]
        fig = plt.figure(figsize=(width, height))
        gs = gridspec.GridSpec(nrows=3, ncols=3, figure=fig)

        for seq in df["seq"].unique():
            subset = df[df["seq"] == seq]
            z1 = subset["midpoint_0"].values
            z2 = subset["midpoint_1"].values
            z3 = subset["midpoint_2"].values
            z1l = np.min(z1)
            z2l = np.min(z2)
            z3l = np.min(z3)
            z1u = np.max(z1)
            z2u = np.max(z2)
            z3u = np.max(z3)

            psi = subset["psi"].values
            psi_t = subset["psi_t"].values
            label = "$\\Psi_{{{}}}(z,t)$".format(seq)
            label_t = "$\\Psi_{{{}}}^{{(NTI)}}(z,t)$".format(seq)

            if seq in {"1", "2", "3"}:
                row, col = 0, int(seq) - 1
                z = {"1": z1, "2": z2, "3": z3}[seq]
                zl = {"1": z1l, "2": z2l, "3": z3l}[seq]
                zu = {"1": z1u, "2": z2u, "3": z3u}[seq]
                ax = fig.add_subplot(gs[row, col])
                ax.plot(
                    z,
                    psi,
                    label=label,
                    color="red",
                    marker="o",
                    ls="",
                    lw=0.5,
                    ms=4.5
                )
                ax.plot(
                    z,
                    psi_t,
                    label=label_t,
                    color="green",
                    ls="solid",
                    lw=3
                )
                ax.set_xlabel(
                    "$z_{{{}}}$".format(seq),
                    fontsize=fontsize_labels
                )
                ax.set_ylabel(label, fontsize=fontsize_labels)
                ax.legend(fancybox=fancy_legend, fontsize=fontsize_legend)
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
                ax.tick_params(axis="x", labelrotation=90)
                ax.set_xlim([zl, zu])

            elif seq in {"12", "13", "23"}:
                row, col = {"12": (1, 0), "13": (1, 1), "23": (1, 2)}[seq]
                x = subset["midpoint_{}".format(int(seq[0]) - 1)].values
                y = subset["midpoint_{}".format(int(seq[1]) - 1)].values
                xl = {"1": z1l, "2": z2l, "3": z3l}[seq[0]]
                xu = {"1": z1u, "2": z2u, "3": z3u}[seq[0]]
                yl = {"1": z1l, "2": z2l, "3": z3l}[seq[1]]
                yu = {"1": z1u, "2": z2u, "3": z3u}[seq[1]]
                psi_grid = psi.reshape(
                    len(np.unique(x)),
                    len(np.unique(y))
                )
                psi_grid_t = psi_t.reshape(
                    len(np.unique(x)),
                    len(np.unique(y))
                )
                X, Y = np.meshgrid(np.unique(x), np.unique(y), indexing="ij")

                # Contour plot with scale_x = aspect[col]*scale_y (Simulated)
                ax2d = fig.add_subplot(gs[row, col])
                levels = np.linspace(0, np.max(psi), 20)
                cmap = cm.get_cmap("Reds")
                cmap.set_under("black")
                norm = cm.colors.Normalize(vmin=0, vmax=np.max(psi))
                ax2d.contourf(
                    X,
                    Y,
                    psi_grid,
                    levels=levels,
                    cmap=cmap,
                    norm=norm
                )
                im = ax2d.imshow(
                    psi_grid.T,
                    extent=[X.min(), X.max(), Y.min(), Y.max()],
                    origin="lower",
                    aspect=aspect[col],
                    cmap=cmap,
                    norm=norm
                )
                ax2d.set_xlabel(
                    "$z_{{{}}}$".format(seq[0]),
                    fontsize=fontsize_labels
                )
                ax2d.set_ylabel(
                    "$z_{{{}}}$".format(seq[1]),
                    fontsize=fontsize_labels
                )
                ax2d.tick_params(
                    which="major",
                    direction="out",
                    top=True,
                    right=True,
                    labelsize=fontsize_labels,
                    length=12
                )
                ax2d.tick_params(
                    which="minor",
                    direction="out",
                    top=True,
                    right=True,
                    labelsize=fontsize_labels,
                    length=6
                )
                ax2d.set_aspect(1 / aspect[col])
                ax2d.xaxis.set_major_locator(mtick.MaxNLocator(nx_breaks))
                ax2d.xaxis.set_minor_locator(mtick.MaxNLocator(4 * nx_breaks))
                ax2d.yaxis.set_major_locator(mtick.MaxNLocator(ny_breaks))
                ax2d.yaxis.set_minor_locator(mtick.MaxNLocator(5 * ny_breaks))
                ax2d.tick_params(axis="x", labelrotation=90)
                ax2d.set_xlim([xl, xu])
                ax2d.set_ylim([yl, yu])

                cbar = fig.colorbar(im, ax=ax2d, shrink=0.8)
                cbar.set_label(label, fontsize=fontsize_labels)

                # Contour plot with scale_x = aspect[col]*scale_y (Theoretical)
                ax2d = fig.add_subplot(gs[row + 1, col])
                levels = np.linspace(0, np.max(psi_t), 20)
                cmap = cm.get_cmap("Greens")
                cmap.set_under("black")
                norm = cm.colors.Normalize(vmin=0, vmax=np.max(psi_t))
                ax2d.contourf(
                    X,
                    Y,
                    psi_grid_t,
                    levels=levels,
                    cmap=cmap,
                    norm=norm
                )
                im = ax2d.imshow(
                    psi_grid_t.T,
                    extent=[X.min(), X.max(), Y.min(), Y.max()],
                    origin="lower",
                    aspect=aspect[col],
                    cmap=cmap,
                    norm=norm
                )
                ax2d.set_xlabel(
                    "$z_{{{}}}$".format(seq[0]),
                    fontsize=fontsize_labels
                )
                ax2d.set_ylabel(
                    "$z_{{{}}}$".format(seq[1]),
                    fontsize=fontsize_labels
                )
                ax2d.tick_params(
                    which="major",
                    direction="out",
                    top=True,
                    right=True,
                    labelsize=fontsize_labels,
                    length=12
                )
                ax2d.tick_params(
                    which="minor",
                    direction="out",
                    top=True,
                    right=True,
                    labelsize=fontsize_labels,
                    length=6
                )
                ax2d.set_aspect(1 / aspect[col])
                ax2d.xaxis.set_major_locator(mtick.MaxNLocator(nx_breaks))
                ax2d.xaxis.set_minor_locator(mtick.MaxNLocator(4 * nx_breaks))
                ax2d.yaxis.set_major_locator(mtick.MaxNLocator(ny_breaks))
                ax2d.yaxis.set_minor_locator(mtick.MaxNLocator(5 * ny_breaks))
                ax2d.tick_params(axis="x", labelrotation=90)
                ax2d.set_xlim([xl, xu])
                ax2d.set_ylim([yl, yu])

                cbar = fig.colorbar(im, ax=ax2d, shrink=0.8)
                cbar.set_label(label_t, fontsize=fontsize_labels)

        topmargin = 0.96
        plt.tight_layout()
        plt.subplots_adjust(top=topmargin)
        plt.close()

        # Superior title
        fig.suptitle(
            "PDF at time: {}".format(t),
            fontsize=fontsize_labels + 6,
            y=0.5*(1 + topmargin)
        )
        frames.append(fig)
    images = [fig_to_array(fig) for fig in frames]

    # Create animation from image list
    fig, ax = plt.subplots(figsize=(width, height))
    im = ax.imshow(images[0])
    ax.axis("off")

    def update_plot(frame_idx):
        im.set_data(images[frame_idx])
        return [im]

    ani = animation.FuncAnimation(
        fig,
        update_plot,
        frames=len(images),
        interval=interval,
        blit=True
    )  # Interval in ms
    plt.show()

    ani.save(
        "{}/{}.mp4".format(output_path, output_name),
        writer="ffmpeg",
        fps=fps
    )

    return 0
