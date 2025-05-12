# -*- coding: utf-8 -*-
"""
Created on Mon March 03 2025

@author: Felipe Abril Bermúdez
"""

# Libraries ----
import warnings
import numpy as np  # type: ignore
import pandas as pd  # type: ignore
import matplotlib.pyplot as plt  # type: ignore
import matplotlib.ticker as mtick  # type: ignore
import matplotlib.gridspec as gridspec  # type: ignore

from matplotlib import cm  # type: ignore
from matplotlib import rcParams  # type: ignore

# Global options ----
warnings.filterwarnings("ignore")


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
            ax.plot(z, psi, label=label, marker="o", ls="--", lw=1, ms=4)
            ax.plot(z, psi_t, label=label_t, ls="solid", lw=3)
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

            # Contour plot with scale_x = aspect[col] * scale_y (Simulated)
            ax2d = fig.add_subplot(gs[row + 1, col])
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

            cbar = fig.colorbar(im, ax=ax2d, shrink=0.8)
            cbar.set_label(label, fontsize=fontsize_labels)

            # Contour plot with scale_x = aspect[col] * scale_y (Theoretical)
            ax2d = fig.add_subplot(gs[row + 2, col])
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

            cbar = fig.colorbar(im, ax=ax2d, shrink=0.8)
            cbar.set_label(label_t, fontsize=fontsize_labels)

    plt.tight_layout()
    plt.show()
    plt.close()
    return fig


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

        d_{1}(t) &= \int_{t_{0}}^{t}d\tau=t-t_{0} \\
        d_{2}(t) &= \int_{t_{0}}^{t}\left[1+f^{2}(\tau)\right]d\tau \\
        d_{3}(t) &= \int_{t_{0}}^{t}\left[1+g^{2}(\tau)\right]d\tau \\
        d_{4}(t) &= \int_{t_{0}}^{t}f(\tau)d\tau \\
        d_{5}(t) &= \int_{t_{0}}^{t}g(\tau)d\tau \\
        d_{6}(t) &= \int_{t_{0}}^{t}f(\tau)g(\tau)d\tau

    where

    .. math::

        f(t) &= k_{1} t^{a_{1}}e^{-b_{1}t}\ln^{c_{1}}{(t + 1)} \\
        g(t) &= k_{2} t^{a_{2}}e^{-b_{2}t}\ln^{c_{2}}{(t + 1)}

    with $a_{i}\geq0$, $b_{i}\geq0$, $c_{i}\geq0$, and $k_{i}\in[0,1]$ for all
    $i\in\{1, 2\}$.

    Parameters:
    -----------
    df_moments : pd.DataFrame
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
        Figure of the theoretical temporal evolution of the O-information and
        the covariance matrix elements.
    """

    # Initialize Plot data
    rcParams.update({
        "font.family": "serif",
        "text.usetex": usetex,
        "pgf.rcfonts": False
    })
    mask = df_moments["parameter"].str.contains("mean")
    df_filtered = df_moments[~mask]

    # Rename parameters
    rows = []
    for seq in df_filtered["seq"].unique():
        subset = df_filtered[df_filtered["seq"] == seq]
        if seq == "2":
            subset["parameter"] = "cov_22"
        elif seq == "3":
            subset["parameter"] = "cov_33"
        elif seq == "13":
            subset["parameter"] = subset["parameter"].replace({
                "cov_12": "cov_13",
                "cov_22": "cov_33"
            })
        elif seq == "23":
            subset["parameter"] = subset["parameter"].replace({
                "cov_11": "cov_22",
                "cov_12": "cov_23",
                "cov_22": "cov_33"
            })
        else:
            pass

        rows.append(subset)

    df_filtered = pd.concat(rows, ignore_index=True)

    # Create figure
    fig = plt.figure(figsize=(width, height))  # Width x Height
    gs = gridspec.GridSpec(
        nrows=3,
        ncols=3,
        figure=fig,
        width_ratios=[1, 1, 1],  # ncols
        height_ratios=[1, 1, 1]  # nrows
    )

    # Plot of covariance elements
    dicc_plot = {
        "cov_11": ["$d_{{1}}(t)$", [0, 0]],
        "cov_22": ["$d_{{2}}(t)$", [0, 1]],
        "cov_33": ["$d_{{3}}(t)$", [0, 2]],
        "cov_12": ["$d_{{4}}(t)$", [1, 0]],
        "cov_13": ["$d_{{5}}(t)$", [1, 1]],
        "cov_23": ["$d_{{6}}(t)$", [1, 2]]
    }

    axes_small = []
    for m, (label, position) in dicc_plot.items():
        row, col = position[0], position[1]
        mask = (df_filtered["parameter"] == m)
        if df_filtered[mask].empty:
            continue

        # Plot values
        ax = fig.add_subplot(gs[row, col])
        for seq in df_filtered[mask]["seq"].unique():
            mask_ = ((mask) & (df_filtered["seq"] == seq))
            subset = df_filtered[mask_]

            t = subset["time"].values
            y = subset["value"].values
            yt = subset["value_t"].values
            label_s = "$\\Psi_{{{}}}$".format(seq)
            label_t = "$\\Psi_{{{}}}^{{(T)}}$".format(seq)
            ax.plot(t, y, label=label_s, marker="o", ls="--", lw=1, ms=2)
            ax.plot(t, yt, label=label_t, ls="solid", lw=2)

        ax.set_xlabel("Time $(t)$", fontsize=fontsize_labels)
        ax.set_ylabel(label, fontsize=fontsize_labels)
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

        axes_small.append(ax)

    # Main subplot in the lower half (Global Error)
    ax_1 = fig.add_subplot(gs[2, :])
    ax_1.set_title("Global Percentual Error ($GPE(\\%)$)")
    for seq in df_filtered["seq"].unique():
        subset = df_filtered[df_filtered["seq"] == seq]
        ax_1.plot(
            subset["time"],
            subset["norm_error"],
            label=seq,
            marker="o",
            ls="--",
            lw=1,
            ms=6
        )
    ax_1.set_xlabel("Time $(t)$", fontsize=fontsize_labels)
    ax_1.set_ylabel(
        "Global Average Error $GPE(\\%)$",
        fontsize=fontsize_labels
    )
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
    plt.show()
    plt.close()

    return fig
