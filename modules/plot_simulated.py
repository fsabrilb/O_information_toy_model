# -*- coding: utf-8 -*-
"""
Created on Mon March 03 2025

@author: Felipe Abril Bermúdez
"""

# Libraries ----
import warnings
import numpy as np  # type: ignore
import pandas as pd  # type: ignore
import misc_functions as mf  # type: ignore
import matplotlib.pyplot as plt  # type: ignore
import matplotlib.ticker as mtick  # type: ignore
import matplotlib.gridspec as gridspec  # type: ignore
import matplotlib.animation as animation  # type: ignore


from matplotlib import cm, colormaps  # type: ignore
from matplotlib import rcParams  # type: ignore
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas  # type: ignore # noqa: 501
# plt.rcParams['animation.ffmpeg_path'] = r"C:\ffmpeg\bin\ffmpeg.exe"

# Global options ----
warnings.filterwarnings("ignore")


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
    matrix of an instantatenous noisy triplet interaction without drift
    vector defined as:

    .. math::

        d_{1}(t) &= \sigma_{1}^{2}(t-t_{0}) \\
        d_{2}(t) &= \int_{t_{0}}^{t}[\sigma_{2}^{2}+f_{2}^{2}(\tau)]d\tau \\
        d_{3}(t) &= \int_{t_{0}}^{t}[\sigma_{3}^{2}+f_{3}^{2}(\tau)]d\tau \\
        d_{4}(t) &= \int_{t_{0}}^{t}\sigma_{1}f_{2}(\tau)d\tau \\
        d_{5}(t) &= \int_{t_{0}}^{t}\sigma_{1}f_{3}(\tau)d\tau \\
        d_{6}(t) &= \int_{t_{0}}^{t}f_{2}(\tau)f_{3}(\tau)d\tau

    where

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
        nrows=4,
        ncols=3,
        figure=fig,
        width_ratios=[1, 1, 1],  # ncols
        height_ratios=[1, 1, 1, 1]  # nrows
    )

    # Plot of covariance elements
    dicc_plot = {
        "mean_1": ["$M_{{1}}(t)$", [0, 0]],
        "mean_2": ["$M_{{2}}(t)$", [0, 1]],
        "mean_3": ["$M_{{3}}(t)$", [0, 2]],
        "cov_11": ["$C_{{11}}(t)$", [1, 0]],
        "cov_22": ["$C_{{22}}(t)$", [1, 1]],
        "cov_33": ["$C_{{33}}(t)$", [1, 2]],
        "cov_12": ["$C_{{12}}(t)$", [2, 0]],
        "cov_13": ["$C_{{13}}(t)$", [2, 1]],
        "cov_23": ["$C_{{23}}(t)$", [2, 2]]
    }

    axes = []
    for m, (label, position) in dicc_plot.items():
        row, col = position[0], position[1]
        mask = (df_moments["parameter"] == m)
        if df_moments[mask].empty:
            continue

        # Plot values
        ax = fig.add_subplot(gs[row, col])
        subset = df_moments[mask]
        t = subset["time"].values
        y = subset["value"].values
        yt = subset["value_t"].values
        label_s = "Simulated data"
        label_t = "Theoretical"
        r2 = 100 * mf.estimate_coefficient_of_determination(y=y, y_fitted=yt)
        mae = mf.estimate_p_norm(x=y, y=yt, p=1) / len(y)
        title = "({}) {}, $R^{{2}}={}\\%$, $MAE=$ {}".format(
            chr(col + 3 * row + 97),
            label,
            np.round(r2, 2),
            mf.define_sci_notation_latex(number=mae, significant_figures=2)
        )

        ax.plot(
            t,
            y,
            label=label_s,
            color="red",
            marker="o",
            ls="",
            lw=0.5,
            ms=4.5
        )
        ax.plot(
            t,
            yt,
            label=label_t,
            color="green",
            ls="solid",
            lw=3
        )

        ax.set_xlabel("$t$", fontsize=fontsize_labels+3)
        ax.set_ylabel(label, fontsize=fontsize_labels+3)
        ax.set_title(title, loc="left", y=1.005, fontsize=fontsize_labels)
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

        axes.append(ax)

    # Main subplot in the lower half (Global Error)
    title = "({}) Global Percentage Error $GPE(\\%)$".format(chr(97 + 9))
    ax_1 = fig.add_subplot(gs[3, :])
    ax_1.plot(
        df_moments["time"],
        df_moments["norm_error"],
        label="$GPE(\\%)$",
        marker="o",
        ls="--",
        lw=0.5,
        ms=6
    )
    ax_1.set_xlabel("$t$", fontsize=fontsize_labels+3)
    ax_1.set_ylabel(
        "Global Percentage Error $GPE(\\%)$",
        fontsize=fontsize_labels+3
    )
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
    ax_1.xaxis.set_minor_locator(mtick.MaxNLocator(5 * nx_breaks))
    ax_1.yaxis.set_major_locator(mtick.MaxNLocator(ny_breaks))
    ax_1.yaxis.set_minor_locator(mtick.MaxNLocator(5 * ny_breaks))
    # ax_1.tick_params(axis="x", labelrotation=90)
    axes.append(ax_1)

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

    # Plot of correlations elements
    dicc_plot_2 = {
        "rho_12": ["$\\rho_{{12}}(t)$", [0]],
        "rho_13": ["$\\rho_{{13}}(t)$", [1]],
        "rho_23": ["$\\rho_{{23}}(t)$", [2]]
    }

    axes_2 = []
    for m, (label, position) in dicc_plot_2.items():
        col = position[0]
        mask = (df_moments["parameter"] == m)
        if df_moments[mask].empty:
            continue

        # Plot values
        ax = fig_2.add_subplot(gs[0, col])
        subset = df_moments[mask]
        t = subset["time"].values
        y = subset["value"].values
        yt = subset["value_t"].values
        label_s = "Simulated data"
        label_t = "Theoretical"
        r2 = 100 * mf.estimate_coefficient_of_determination(y=y, y_fitted=yt)
        title = "({})".format(chr(col + 97))

        ax.plot(
            t,
            y,
            label=label_s,
            color="red",
            marker="o",
            ls="",
            lw=0.5,
            ms=4.5
        )
        ax.plot(
            t,
            yt,
            label=label_t,
            color="green",
            ls="solid",
            lw=3
        )

        ax.set_xlabel("$t$", fontsize=fontsize_labels+3)
        ax.set_ylabel(label, fontsize=fontsize_labels+3)
        ax.set_title(title, loc="left", y=1.005, fontsize=fontsize_labels+3)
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

        axes_2.append(ax)

    # Main subplot in the lower half (Sign of the O-information functional)
    def g_func(rho_12, rho_13, rho_23):
        s1 = 2 * rho_12 * rho_13 * rho_23
        s2 = rho_12 * rho_12 * rho_13 * rho_13
        s3 = rho_12 * rho_12 * rho_23 * rho_23
        s4 = rho_13 * rho_13 * rho_23 * rho_23
        s5 = np.power(rho_12 * rho_13 * rho_23, 2)
        return s1 - s2 - s3 - s4 + s5

    df_1 = df_moments[df_moments["parameter"] == "rho_12"]
    df_2 = df_moments[df_moments["parameter"] == "rho_13"]
    df_3 = df_moments[df_moments["parameter"] == "rho_23"]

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
    r2 = 100 * mf.estimate_coefficient_of_determination(y=y, y_fitted=yt)
    title = "(d)"

    ax_2 = fig_2.add_subplot(gs[1, :])
    ax_2.plot(
        t,
        y,
        label=label_s,
        color="red",
        marker="o",
        ls="",
        lw=0.5,
        ms=4.5
    )
    ax_2.plot(
        t,
        yt,
        label=label_t,
        color="green",
        ls="solid",
        lw=3
    )
    ax_2.axhline(y=0, c="black", ls="--", lw=2)

    ax_2.set_xlabel("$t$", fontsize=fontsize_labels+3)
    ax_2.set_ylabel(
        "$g[\\rho_{{12}}, \\rho_{{13}}, \\rho_{{23}}]$",
        fontsize=fontsize_labels+3
    )
    ax_2.set_title(title, loc="left", y=1.005, fontsize=fontsize_labels+3)
    ax_2.legend(
        fancybox=fancy_legend,
        shadow=True,
        fontsize=fontsize_legend
    )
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
    axes_2.append(ax_2)

    plt.tight_layout()
    plt.close()

    return fig, axes, fig_2, axes_2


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
    gs = gridspec.GridSpec(nrows=4, ncols=3, figure=fig)

    axes = []
    for seq in df["seq"].unique():
        subset = df[df["seq"] == seq]
        z1 = subset["midpoint_0"].values
        z2 = subset["midpoint_1"].values
        z3 = subset["midpoint_2"].values
        psi = subset["psi"].values
        psi_t = subset["psi_t"].values
        label = "$\\Psi_{{{}}}(z,t)$".format(seq)
        label_t = "$\\Psi_{{{}}}^{{(T)}}(z,t)$".format(seq)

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

            # 3D surface
            ax3d = fig.add_subplot(gs[row, col], projection="3d")
            ax3d.plot_surface(
                X,
                Y,
                psi_grid_t,
                label=label_t,
                cmap="Greens",
                edgecolor="none"
            )
            ax3d.plot_surface(
                X,
                Y,
                psi_grid,
                label=label,
                cmap="Reds",
                edgecolor="none"
            )
            ax3d.set_xlabel(
                "$z_{{{}}}$".format(seq[0]),
                fontsize=fontsize_labels
            )
            ax3d.set_ylabel(
                "$z_{{{}}}$".format(seq[1]),
                fontsize=fontsize_labels
            )
            ax3d.set_zlabel(label, fontsize=fontsize_labels)
            ax3d.xaxis.set_major_locator(mtick.MaxNLocator(10))
            ax3d.xaxis.set_minor_locator(mtick.MaxNLocator(20))
            ax3d.yaxis.set_major_locator(mtick.MaxNLocator(10))
            ax3d.yaxis.set_minor_locator(mtick.MaxNLocator(20))
            ax3d.zaxis.set_major_locator(mtick.MaxNLocator(10))
            ax3d.zaxis.set_minor_locator(mtick.MaxNLocator(20))
            ax3d.legend(fontsize=fontsize_legend)
            axes.append(ax3d)

            # Contour plot with scale_x = aspect[col] * scale_y (Simulated)
            ax2d = fig.add_subplot(gs[row + 1, col])
            levels = np.linspace(0, np.max(psi), 20)
            cmap = colormaps["Reds"]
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
            ax2d = fig.add_subplot(gs[row + 2, col])
            levels = np.linspace(0, np.max(psi_t), 20)
            cmap = colormaps["Greens"]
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
        ncols=3,
        figure=fig,
        width_ratios=[1, 1, 1],  # ncols
        height_ratios=[1]  # nrows
    )

    # Main subplot in the lower half (right corner)
    y = df_oinfo[~df_oinfo["omega_t"].isna()]["omega"].values
    yt = df_oinfo[~df_oinfo["omega_t"].isna()]["omega_t"].values
    label = "O-information $\\Omega(t)$"
    r2 = 100 * mf.estimate_coefficient_of_determination(y=y, y_fitted=yt)
    mae = mf.estimate_p_norm(x=y, y=yt, p=1) / len(y)
    title = "({}) {}, $R^{{2}}={}\\%$, $MAE=$ {}".format(
        chr(97),
        label,
        np.round(r2, 2),
        mf.define_sci_notation_latex(number=mae, significant_figures=2)
    )

    ax_1 = fig.add_subplot(gs[0, :])
    ax_1.plot(
        df_oinfo["time"],
        df_oinfo["omega"],
        label="Simulated data",
        color="red",
        marker="o",
        ls="",
        lw=0.5,
        ms=6
    )
    ax_1.plot(
        df_oinfo["time"],
        df_oinfo["omega_t"],
        label="Theoretical",
        color="green",
        ls="solid",
        lw=3
    )

    ax_1.axhline(y=0, c="black", ls="--", lw=2)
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
        gs = gridspec.GridSpec(nrows=4, ncols=3, figure=fig)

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
            label_t = "$\\Psi_{{{}}}^{{(T)}}(z,t)$".format(seq)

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

                # 3D surface
                ax3d = fig.add_subplot(gs[row, col], projection="3d")
                ax3d.plot_surface(
                    X,
                    Y,
                    psi_grid_t,
                    label=label_t,
                    cmap="Greens",
                    edgecolor="none"
                )
                ax3d.plot_surface(
                    X,
                    Y,
                    psi_grid,
                    label=label,
                    cmap="Reds",
                    edgecolor="none"
                )
                ax3d.set_xlabel(
                    "$z_{{{}}}$".format(seq[0]),
                    fontsize=fontsize_labels
                )
                ax3d.set_ylabel(
                    "$z_{{{}}}$".format(seq[1]),
                    fontsize=fontsize_labels
                )
                ax3d.set_zlabel(label, fontsize=fontsize_labels)
                ax3d.xaxis.set_major_locator(mtick.MaxNLocator(10))
                ax3d.xaxis.set_minor_locator(mtick.MaxNLocator(20))
                ax3d.yaxis.set_major_locator(mtick.MaxNLocator(10))
                ax3d.yaxis.set_minor_locator(mtick.MaxNLocator(20))
                ax3d.zaxis.set_major_locator(mtick.MaxNLocator(10))
                ax3d.zaxis.set_minor_locator(mtick.MaxNLocator(20))
                ax3d.legend(fontsize=fontsize_legend)
                ax3d.set_xlim([xl, xu])
                ax3d.set_ylim([yl, yu])

                # Contour plot with scale_x = aspect[col]*scale_y (Simulated)
                ax2d = fig.add_subplot(gs[row + 1, col])
                levels = np.linspace(0, np.max(psi), 20)
                cmap = colormaps["Reds"]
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
                ax2d = fig.add_subplot(gs[row + 2, col])
                levels = np.linspace(0, np.max(psi_t), 20)
                cmap = colormaps["Greens"]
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
