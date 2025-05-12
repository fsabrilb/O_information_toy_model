***Preprint:*** [arXiv:2410.01387 [math-ph]](https://arxiv.org/abs/2410.01387v1)

# Emergence of high-order behavior in stochastic systems with low-order interactions

This repository implements a stochastic toy model to explore the behavior of O-information ($\Omega$) —a multivariate metric that quantifies the balance between redundancy and synergy in systems of interacting variables. It simulates triplet interactions via stochastic differential equations (SDEs), evaluates theoretical and empirical distributions, and compares statistical properties with the analytical O-information.

This framework can serve both as a pedagogical tool and as a sandbox for testing ideas around high-order information theory, diffusion processes, and entropy estimation.

## File structure

The structure of the data repository consists of:

*   ***Modules:*** It corresponds to the different modules developed in Python for the development of the study, namely:
    *   **estimate_brownian_motion.py:** Module designed for the simulation of the restricted Brownian motion ($RBM$) and for the implementation of theoretical expresions for the temporal Renyi entropy.
    *   **estimate_geometric_brownian_motion.py:** Module designed for the simulation of the restricted geometric Brownian motion ($RGBM$) and for the implementation of theoretical expresions for the temporal Renyi entropy.
    *   **misc_functions.py:** Module designed for the auxiliary functions used in all modules. For instance, the parallelization of simulations.
    *   **eda_:** Module designed for the exploratory data analysis (plots) of the $RBM$.

*   ***Logs (optional):*** It corresponds to an optional folder in which different log files are generated to know what is failing in any of the parallelized functions in the different modules of the data repository if any of these files suddenly stops working.

*   ***Output files:*** It corresponds to the folder with the output files after processing different data sets. For example, in this folder, the figures and tables for analysis will be by default.

*   ***Scripts:*** It corresponds to different Jupyter notebooks where the study analyses were carried out and to emphasize some additional aspects, a section is dedicated to them later.

## Metadata of the data sets

The metadata of the different dataframes obtained from the modules has similar structure where the ```time``` column refers to the computational time to integrate the stochastic processes and ```value``` column is the value of the stochastic processes for each time. Finally, other variables as ```simulation``` or ```restricted``` are in the dataframes and represents the simulation number (simulation ID) and the impose of a threshold in the stochastic process, repectively.

## Scripts order

The set of codes developed for this data repository is divided into two parts specified below.

### Probability density function (PDF)

To estimate a PDF evolution: ```estimate_distribution_sp.ipynb```

### Entropy production rate (fts)

To estimate a entropy production rate: ```estimate_distribution_bm.ipynb``` and ```estimate_distribution_gbm.ipynb```

## Code/Software

All the information shown in this data repository is organized in the different folders mentioned and with all the files shown in the following public Github repository [[1]](#references).

To run the different notebooks in the ```scripts``` folder, it is recommended to use version 2.1.4 of ```pandas``` and version 1.24.4 of ```numpy```. Also, it is recommended to install other Python libraries such as ```tqdm```.

## References

\[1] F. Abril. *Fokker Planck Distribution*. Github repository. Available on: [https://github.com/fsabrilb/Fokker_Planck_Distribution](https://github.com/fsabrilb/Fokker_Planck_Distribution)
