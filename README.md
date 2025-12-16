***Preprint:*** [arXiv:2410.01387 [math-ph]](https://arxiv.org/abs/2410.01387v1)

# Emergence of high-order behavior in stochastic systems with low-order interactions

This repository implements a stochastic toy model to explore the behavior of O-information ($\Omega$) —a multivariate metric that quantifies the balance between redundancy and synergy in systems of interacting variables. It simulates triplet interactions via stochastic differential equations (SDEs), evaluates theoretical and empirical distributions, and compares statistical properties with the analytical O-information.

This framework can serve both as a pedagogical tool and as a sandbox for testing ideas around high-order information theory, diffusion processes, and entropy estimation.

## Introduction

The O-information toy model is based on a set of coupled stochastic differential equations (_SDEs_) given by:

\begin{align}
    dz_{1}(t) &= \mu_{1}(t)dt + \sigma_{1}dW_{1}(t) + m(z_{1}, z_{2}, z_{3})dt, \\
    dz_{2}(t) &= \mu_{2}(t)dt + \sigma_{2}dW_{2}(t) + f_{2}(t)dW_{1}(t), \\
    dz_{3}(t) &= \mu_{3}(t)dt + \sigma_{3}dW_{3}(t) + f_{3}(t)dW_{1}(t)
\end{align}

where $\boldsymbol{W}(t)=\left(W_{1}(t), W_{2}(t), W_{3}(t) \right)$ are three independent Wiener process, $f_{2}(t)$ and $f_{3}(t)$ represent the temporal strengths between $z_{1}(t)$ and $z_{2}(t)$, and $z_{1}(t)$ and $z_{3}(t)$, respectively. For both temporal strengths, we assume that:

\begin{align}
    f_{2}(t) &= \Phi(t, \alpha_{1}, \beta_{1}, \gamma_{1}, k_{1}\sigma_{1}) \tag{4}, \\
    f_{3}(t) &= \Phi(t, \alpha_{2}, \beta_{2}, \gamma_{2}, k_{2}\sigma_{1}) \tag{5}, 
\end{align}

where

\begin{equation}
    \Phi(t, \alpha, \beta, \gamma, \varphi) = \varphi\; t^{\alpha} e^{-\beta t} \ln^{\gamma}{(t+1)}. \tag{6}
\end{equation}

Also, for the drift $m\left(\boldsymbol{z}\right)$, we assume the usual terms for the high-order interactions, i.e., an interaction of the form

\begin{align}
    m(\boldsymbol{z}) &= m_{1}e_{1}(z_{1}, z_{2}, z_{3}) + m_{2}e_{2}(z_{1}, z_{2}, z_{3}) + m_{3}e_{3}(z_{1}, z_{2}, z_{3}) \notag \\
    &= m_{1}\left(z_{1} + z_{2} + z_{3}\right) + m_{2}\left(z_{1}z_{2} + z_{1}z_{3} + z_{2}z_{3}\right) + m_{3}z_{1}z_{2}z_{3}, \tag{7}
\end{align}

where $e_{1}(z_{1}, z_{2}, z_{3})$, $e_{2}(z_{1}, z_{2}, z_{3})$, and $e_{3}(z_{1}, z_{2}, z_{3})$ are named the _elementary symmetric polynomials_.

It is important to highlight that $\boldsymbol{z}_{0}=(z_{01}, z_{02}, z_{03})$ is the initial condition of the system, i.e., $\boldsymbol{z}(t=t_{0})=\boldsymbol{z}_{0}$, and the covariance matrix $C(t)$ are defined as:

\begin{equation}
    D(t)=\left(\begin{array}{ccc}
        C_{11}(t) & C_{12}(t) & C_{13}(t) \\
        C_{12}(t) & C_{22}(t) & C_{23}(t) \\
        C_{13}(t) & C_{23}(t) & C_{33}(t)
    \end{array}\right)=\left(\begin{array}{ccc}
        \sigma_{1}^{2}(t-t_{0}) & \int_{t_{0}}^{t}\sigma_{1}f_{2}(\tau)d\tau & \int_{t_{0}}^{t}\sigma_{1}f_{3}(\tau)d\tau \\
        \int_{t_{0}}^{t}\sigma_{1}f_{2}(\tau)d\tau & \int_{t_{0}}^{t}(\sigma_{2}^{2}+f_{2}^{2}(\tau))d\tau & \int_{t_{0}}^{t}f_{2}(\tau)f_{3}(\tau)d\tau \\
        \int_{t_{0}}^{t}\sigma_{1}f_{3}(\tau)d\tau & \int_{t_{0}}^{t}f_{2}(\tau)f_{3}(\tau)d\tau & \int_{t_{0}}^{t}(\sigma_{3}^{2}+f_{3}^{2}(\tau))d\tau
    \end{array}\right) \tag{11},
\end{equation}

while $D_{1}(t)$, $D_{2}(t)$, and $D_{3}(t)$ are the principal minors given as

\begin{align}
    D_{1}(t) &= C_{11}(t) C_{22}(t) - C_{12}^{2}(t), \tag{12} \\
    D_{2}(t) &= C_{11}(t) C_{33}(t) - C_{13}^{2}(t), \tag{13} \\
    D_{3}(t) &= C_{22}(t) C_{33}(t) - C_{23}^{2}(t). \tag{14}
\end{align}

## File structure

The structure of the data repository consists of:

*   ***Modules:*** It corresponds to the different modules developed in Python for the development of the study, namely:
    *   **estimate_high_order_metrics.py:** Module designed for the estimation of O-information using simulated data and the [High-Order interactions (HoI)](https://brainets.github.io/hoi/) python library. After estimating the O-information $\Omega(t)$ it is possible to see its temporal evolution and compares with the theoretical value.
    *   **estimate_moments_method.py:** Module designed for the estimation of mean and elements of the covariance matrix in the simulated data. Furthermore, the data is compared with the theoretical values to estimate the percentual error ($GPE(\%)$).
    *   **get_theoretical_model.py:** Module designed for the estimation of the theoretical expressions of the noisy triplet model (toy model for the O-information).
    *   **misc_functions.py:** Module designed for the auxiliary functions used in all modules. For instance, the parallelization of simulations.
    *   **plot_drift_evolution:** Module designed for the plotting of temporal evolution of moments method and O-information **when the deterministic high-order interaction is non-null**. Additionally, make an animation for the marginal distribution fittings.
    *   **plot_simulated:** Module designed for the plotting of temporal evolution of moments method and O-information. Additionally, make an animation for the marginal distribution fittings.
    *   **plot_theoretical_model:** Module designed for the plotting of theoretical temporal evolution of the marginal probability density functions.
    *   **run_simulation:** Module designed for the parallel running of the simulations.
    *   **summarize_drift_evolution:** Module designed for the summarize of the different O-information curves when the deterministic HoI (drift vector) is turned on.

*   ***Logs (optional):*** It corresponds to an optional folder in which different log files are generated to know what is failing in any of the parallelized functions in the different modules of the data repository if any of these files suddenly stops working.

*   ***Output files:*** It corresponds to the folder with the output files after processing different data sets. For example, in this folder, the figures and tables for analysis will be by default.

*   ***Scripts:*** It corresponds to different Jupyter notebooks where the study analyses were carried out and to emphasize some additional aspects, a section is dedicated to them later.

## Metadata of the data sets

The metadata of the different dataframes obtained from the modules has similar structure where the ```time``` column refers to the computational time to integrate the stochastic processes and ```z_j``` column is the value of the stochastic processes for each time. Finally, other variables as ```simulation``` is in the dataframes and represents the simulation number (simulation ID).

## Scripts order

The set of codes developed for this data repository is divided into four parts specified below.

### Theoretical model

To check the behavior of the theoretical expressions ```example_theoretical_model.ipynb```

### Probability density function (PDF)

To estimate the marginal and joint probability distribution evolution: ```compare_pdf.ipynb```

### Temporal evolution of O-information

To estimate the O-information evolution: ```compare_oinfo.ipynb```

### Temporal evolution with drift

To estimate the temporal evolution of the model when the drift vector is introduced:
* ```generate_drift_evolution_data.ipynb```: Generate simulated data for different combinations of m's.
* ```generate_drift_evolution_moments_data.ipynb```: Generate the moments and O-information data from the simulated data.
* ```deterministic_hoi_evolution.ipynb```: Plot the different curves of O-information for the deterministic HoI (drift vector).

## Code/Software

All the information shown in this data repository is organized in the different folders mentioned and with all the files shown in the following public Github repository [[1]](#references).

To run the different notebooks in the ```scripts``` folder, it is recommended to use version 2.1.4 of ```pandas``` and version 1.24.4 of ```numpy```. Also, it is recommended to install other Python libraries such as ```tqdm```, and ```hoi```.

## References

\[1] F. Abril. *O-information toy model*. Github repository. Available on: [https://github.com/fsabrilb/O_information_toy_model](https://github.com/fsabrilb/O_information_toy_model)
