# Probabilistic-Geothermal-Gradient

Robust Bayesian regression: synthetic example 

Comparison of robust likelihoods in **Gaussian processes (GPs)** and **Bayesian neural networks (BNNs)** on a 1D
synthetic example with outliers, with XGBoost as a baseline.

The four likelihoods, for both GPs and BNNs:

| Likelihood | Noise |
|---|---|
| Gaussian | ε ~ N(0, σ²) |
| Laplace | ε ~ Laplace(0, b) |
| Student-t | ε ~ s·T(ν), ν learned |
| Gaussian-uniform (GU) | mixture π(x)·N(f(x), σ²) + (1 − π(x))·U(y_min, y_max), where π(x) = P(inlier \| x) is modelled by a second GP (or a second network output) |

## Data

1D synthetic example of Park et al. (2022), *Robust Gaussian process regression with a bias
model*, Pattern Recognition 124, 108444:

- f(x) = 0.3 + 0.4x + 0.5·sin(2.7x) + 1.1/(1 + x²), with x ~ U(−3, 3)
- 300 training points with noise ε ~ (1 − q)·N(0, σ²) + q·N(±μo, σ²), with q = 0.2, μo = 5 and σ² = μo/12.
  The sign of each outlier is + or − with probability 1/2.
- 1000 noise-free test points (y = f).
- One replicate. The data are generated with a fixed seed in `common.generate_data()`, so there are no data files.

## Contents

```
├── 01-gp.ipynb         GPs with the 4 likelihoods
├── 02-bnn.ipynb        BNNs with the 4 likelihoods
├── 03-xgboost.ipynb    XGBoost (Optuna with cross-validation on the training set)
├── gp.py               GP model (GPyTorch)
├── bnn.py              BNN model (Pyro)
├── common.py           data, metrics, and export of the TikZ figure and the table
└── results/            what the notebooks produce
```

Each notebook fits each model in its own cell and shows its metrics on the noise-free test set (MSE, MAE, R² and
NLPD with the predictive of y) and a quick view of the fit. At the end it exports to `results/`:

- `fits-all.tex`: single figure with every model: GPs in the left column, BNNs in the right one (one row per
  likelihood) and XGBoost at the bottom.
- `metrics-table.tex`: single table with every model run so far (MSE, MAE, R² and NLPD).
- `document.tex`: document with the single table and the single figure. It is compiled to `document.pdf` if `pdflatex`
  is available.
- The `.dat` files read by the figures and `metrics-<family>.csv`.

The figures do not embed data: they load the `.dat` files in `results/`. To use them in another document you need
`pgfplots` (compat 1.18) with the `fillbetween` and `groupplots` libraries, and `amsmath`. If you move them to
another folder, define `\newcommand{\demopath}{<folder with the .dat files>}`.

## How to reproduce

Run the three notebooks, in any order. The single figure needs the results of the three notebooks, so the document is complete
once all three have been run. 



