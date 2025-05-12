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
import get_theoretical_model as gtm  # type: ignore
import matplotlib.gridspec as gridspec  # type: ignore

from matplotlib import cm  # type: ignore
from matplotlib import rcParams  # type: ignore

# Global options ----
warnings.filterwarnings("ignore")


# Plot theoretical O-information for non-drift case ----
def plot_theoretical_oinfo(
    t: np.ndarray,
    t0: float,
    params: tuple,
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
    $i\in\{1, 2\}$. Also, the elements of covariance matrix and minors are
    plotted.

    Parameters:
    -----------
    t : np.ndarray
        Times where the O-information is estimated.
    t0 : float
        The lower limit of integration (starting time).
    params : tuple
        Additional parameters required for the diffusion matrix function. The
        values are described by:
            - $a_{i}$: Strength of the polynomial interaction.
            - $b_{i}$: Strength of the exponential interaction.
            - $c_{i}$: Strength of the logarithmic interaction.
            - $k_{i}$: Amplitude of the temporal strength.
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
    axes_small
        Axes of the theoretical temporal evolution of the O-information and the
        covariance matrix elements to add more plots.
    """

    # Definition of parameters
    d1 = [gtm.estimate_dn(t=tau, t0=t0, n=1, params=params) for tau in t]
    d2 = [gtm.estimate_dn(t=tau, t0=t0, n=2, params=params) for tau in t]
    d3 = [gtm.estimate_dn(t=tau, t0=t0, n=3, params=params) for tau in t]
    d4 = [gtm.estimate_dn(t=tau, t0=t0, n=4, params=params) for tau in t]
    d5 = [gtm.estimate_dn(t=tau, t0=t0, n=5, params=params) for tau in t]
    d6 = [gtm.estimate_dn(t=tau, t0=t0, n=6, params=params) for tau in t]

    d1 = np.array(d1)
    d2 = np.array(d2)
    d3 = np.array(d3)
    d4 = np.array(d4)
    d5 = np.array(d5)
    d6 = np.array(d6)

    # Definition of minors
    D1 = d2 * d3 - np.power(d6, 2)
    D2 = d1 * d3 - np.power(d5, 2)
    D3 = d1 * d2 - np.power(d4, 2)

    # Determinant of the whole matrix
    D = d1 * d2 * d3 + 2 * d4 * d5 * d6
    D = D - d1 * np.power(d6, 2) - d2 * np.power(d5, 2) - d3 * np.power(d4, 2)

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

    # Plot of covariance elements and principal minors
    dicc_plot = {
        1: [d1, [0, 0]],
        2: [d2, [0, 1]],
        3: [d3, [0, 2]],
        4: [d4, [1, 0]],
        5: [d5, [1, 1]],
        6: [d6, [1, 2]],
        7: [D1, [2, 0]],
        8: [D2, [2, 1]],
        9: [D3, [2, 2]],
        10: [D, [3, 0]]
    }
    axes_small = []
    for n, data in dicc_plot.items():
        # Print actual plot row and column
        row, col = data[1]
        y = data[0]
        if n <= 6:
            label = "$d_{{{}}}(t)$".format(n)
        elif (n > 6) and (n <= 9):
            label = "$D_{{{}}}(t)$".format(n - 6)
        else:
            label = "Determinant $D(t)$"

        # Plot values
        ax = fig.add_subplot(gs[row, col])
        ax.plot(t, y, label=label, ls="solid", lw=3)
        ax.axhline(y=0, c="black", ls="--", lw=2)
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

    # Main subplot in the lower half (right corner)
    oinfo = [
        gtm.estimate_oinfo(
            t=tau,
            t0=t0,
            params=params
        ) for tau in t
    ]
    ax_1 = fig.add_subplot(gs[3, 1:])
    ax_1.set_title("O-information toy model")
    ax_1.plot(
        t,
        oinfo,
        label="O-information $\\Omega(t)$",
        ls="solid",
        lw=3
    )
    ax_1.axhline(y=0, c="black", ls="--", lw=2)
    ax_1.set_xlabel("Time $(t)$", fontsize=fontsize_labels)
    ax_1.set_ylabel("O-information $\\Omega(t)$", fontsize=fontsize_labels)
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

    axes_small.append(ax_1)

    plt.tight_layout()
    plt.close()

    return fig, axes_small


# Plot theoretical Probability Density Function (PDF) for non-drift case ----
def plot_theoretical_pdf(
    t: float,
    t0: float,
    z_bounds: np.ndarray,
    points: np.ndarray,
    z0: np.ndarray,
    params: tuple,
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
    Plot the marginal probability density functions (PDFs) of an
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
    t : np.ndarray
        Times where the PDFs are estimated (current time).
    t0 : float
        The lower limit of integration (starting time).
    z_bounds : np.ndarray
        Range of values per coordinate (stochastic variable).
    point : np.ndarray
        Number of points per coordinate (stochastic variable).
    z0 : np.ndarray
        Initial condition of the toy model path.
    params : tuple
        Additional parameters required for the diffusion matrix function. The
        values are described by:
            - $a_{i}$: Strength of the polynomial interaction.
            - $b_{i}$: Strength of the exponential interaction.
            - $c_{i}$: Strength of the logarithmic interaction.
            - $k_{i}$: Amplitude of the temporal strength.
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
    df : pd.DataFrame
        Dataframe with the theoretical values at a time t.
    """
    # Definition of parameters (diffusion integrals)
    d1 = gtm.estimate_dn(t=t, t0=t0, n=1, params=params)
    d2 = gtm.estimate_dn(t=t, t0=t0, n=2, params=params)
    d3 = gtm.estimate_dn(t=t, t0=t0, n=3, params=params)
    d4 = gtm.estimate_dn(t=t, t0=t0, n=4, params=params)
    d5 = gtm.estimate_dn(t=t, t0=t0, n=5, params=params)
    d6 = gtm.estimate_dn(t=t, t0=t0, n=6, params=params)

    # Initialize Plot data
    rcParams.update({
        "font.family": "serif",
        "text.usetex": usetex,
        "pgf.rcfonts": False
    })

    # Define sequences and resolution
    dicc_sequences = {
        "1": [points[0], 1, 1],
        "2": [1, points[1], 1],
        "3": [1, 1, points[2]],
        "12": [points[0], points[1], 1],
        "13": [points[0], 1, points[2]],
        "23": [1, points[1], points[2]],
        "123": [points[0], points[1], points[2]]
    }

    df = []
    for sequence, shape in dicc_sequences.items():
        z1_vals = np.linspace(z_bounds[0][0], z_bounds[0][1], shape[0])
        z2_vals = np.linspace(z_bounds[1][0], z_bounds[1][1], shape[1])
        z3_vals = np.linspace(z_bounds[2][0], z_bounds[2][1], shape[2])

        z1, z2, z3 = np.meshgrid(z1_vals, z2_vals, z3_vals, indexing="ij")
        z = np.stack([z1.ravel(), z2.ravel(), z3.ravel()], axis=-1)

        psi = gtm.estimate_marginal_pdf_toy_model(
            t=t,
            t0=t0,
            z=z,
            z0=z0,
            params=params,
            sequence=sequence
        )
        df.append(pd.DataFrame({
            "seq": sequence,
            "d1": d1,
            "d2": d2,
            "d3": d3,
            "d4": d4,
            "d5": d5,
            "d6": d6,
            "z1": z[:, 0],
            "z2": z[:, 1],
            "z3": z[:, 2],
            "psi": psi
        }))

    df = pd.concat(df, ignore_index=True)

    fig = plt.figure(figsize=(width, height))
    gs = gridspec.GridSpec(nrows=3, ncols=3, figure=fig)

    axes = []
    for seq in df["seq"].unique():
        subset = df[df["seq"] == seq]
        z1 = subset["z1"].values
        z2 = subset["z2"].values
        z3 = subset["z3"].values
        psi = subset["psi"].values
        label = "$\\Psi_{{{}}}(z,t)$".format(seq)

        if seq in {"1", "2", "3"}:
            row, col = 0, int(seq) - 1
            z = {"1": z1, "2": z2, "3": z3}[seq]
            ax = fig.add_subplot(gs[row, col])
            ax.plot(z, psi, label=label, ls="solid", lw=3)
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
            x = subset["z{}".format(seq[0])].values
            y = subset["z{}".format(seq[1])].values
            psi_grid = psi.reshape(len(np.unique(x)), len(np.unique(y)))
            X, Y = np.meshgrid(np.unique(x), np.unique(y), indexing="ij")

            # 3D surface
            ax3d = fig.add_subplot(gs[row, col], projection="3d")
            ax3d.plot_surface(
                X,
                Y,
                psi_grid,
                label=label,
                cmap="hot",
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

            # Contour plot with scale_x = aspect[col] * scale_y
            ax2d = fig.add_subplot(gs[row + 1, col])
            levels = np.linspace(0, np.max(psi), 20)
            cmap = cm.get_cmap("hot")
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

    plt.tight_layout()
    plt.close()
    return fig, axes, df
