---
layout: post
title: "Maximum likelihood for any Machine Learning model, with hyperparameters as the parameters: a suggestion for a generalization of GLMs, Pt.2"
description: "Take the likelihoods of glmnet, replace the linear predictor by the predictions of any model, and evaluate them on held-out data. The hyperparameters become the parameters to estimate, and tuning becomes maximum likelihood. Pt.2"
date: 2026-12-26
categories: [R, Python]
comments: true
---

This post is the sequel to [Maximum likelihood for any Machine Learning model, with hyperparameters as the parameters: a suggestion for a generalization of GLMs](https://thierrymoudiki.github.io/blog/2026/12/24/r/python/glmagnostic).

Generalized Linear Models (GLMs) do maximize a penalized likelihood that depends on a linear predictor

$$
\eta = \beta_0 + x^\top\beta.
$$

But **What if we replaced this linear predictor with the predictions of an arbitrary model: a random forest, a support vector machine, a neural network, or any other learning algorithm for Poisson, binomial, multinomial, Gaussian, or Cox responses?**

The [R](https://github.com/Techtonique/unifiedml) (in class `GLMAgnostic`) and python package [`glmagnostic`](https://github.com/Techtonique/glmagnostic) implements this idea, and the following code snippet shows how to benchmark it on built-in scikit-learn datasets.


```python
!pip install git+https://github.com/Techtonique/glmagnostic
```


```python
"""Benchmark glmagnostic on built-in scikit-learn datasets.

For each (dataset, estimator) we compare three ways of choosing the
hyperparameters, all using the same training / calibration / test split:

- ``default``   : estimator defaults (no tuning);
- ``conv``      : same candidates, chosen by conventional score on the
                  calibration set (MSE for regression, accuracy for
                  classification) via ``RandomizedSearchCV`` + ``PredefinedSplit``;
- ``glmagnostic``: same candidates, chosen by calibration log-likelihood.

Test metrics: mean log-likelihood per observation (higher is better) and
the conventional metric. Wall-clock timings (seconds) are stored as
``fit_time_s`` (whole selection procedure; ``conv`` includes its final refit)
and ``predict_time_s`` (on the test set).

Outputs: ``results_sklearn_datasets.csv``, ``results_optimizers.csv``,
``test_loglik.png``, ``fit_time.png``.
"""

import warnings
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, load_wine
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import (PredefinedSplit, RandomizedSearchCV,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from glmagnostic import GLMAgnosticClassifier, GLMAgnosticRegressor
from glmagnostic.distributions import FAMILIES, Categorical

warnings.filterwarnings("ignore")
N_ITER, SEED = 25, 123
COLORS = {"default": "#8a8a8a", "conv": "#f47230", "glmagnostic": "#257de0"}
MARKERS = {"default": "s", "conv": "D", "glmagnostic": "o"}
SIZES = {"default": 55, "conv": 130, "glmagnostic": 45}  # ties stay visible

TREE_REG = {"max_depth": [3, 5, 8, None], "min_samples_leaf": randint(1, 40),
            "max_features": uniform(0.2, 0.8)}
TREE_CLF = {"max_depth": [2, 4, 8, None], "min_samples_leaf": randint(1, 30),
            "max_features": uniform(0.1, 0.9)}
HGB = {"learning_rate": loguniform(0.01, 0.5), "max_leaf_nodes": randint(4, 64),
       "min_samples_leaf": randint(5, 60), "l2_regularization": loguniform(1e-3, 10),
       "max_iter": randint(20, 300)}

REGRESSORS = {
    "RandomForest": (RandomForestRegressor(n_estimators=200, random_state=SEED), TREE_REG),
    "ExtraTrees": (ExtraTreesRegressor(n_estimators=200, random_state=SEED), TREE_REG),
    "HistGB": (HistGradientBoostingRegressor(random_state=SEED), HGB),
}
CLASSIFIERS = {
    "RandomForest": (RandomForestClassifier(n_estimators=200, random_state=SEED), TREE_CLF),
    "ExtraTrees": (ExtraTreesClassifier(n_estimators=200, random_state=SEED), TREE_CLF),
    "HistGB": (HistGradientBoostingClassifier(random_state=SEED), HGB),
}


def timed(func, *args, **kwargs):
    """Return ``(func(*args, **kwargs), elapsed seconds)``."""
    start = perf_counter()
    out = func(*args, **kwargs)
    return out, perf_counter() - start


def split3(X, y, stratify=False):
    """60 / 20 / 20 train / calibration / test split."""
    s = y if stratify else None
    X_tmp, X_test, y_tmp, y_te = train_test_split(X, y, test_size=0.2,
                                                random_state=SEED, stratify=s)
    s = y_tmp if stratify else None
    X_train, X_calibration, y_train, y_calibration = train_test_split(X_tmp, y_tmp, test_size=0.25,
                                              random_state=SEED, stratify=s)
    return X_train, X_calibration, X_test, y_train, y_calibration, y_te


def conventional_selection(obj, space, scoring, X_train, y_train, X_calibration, y_calibration):
    """Same candidates as glmagnostic, selected by ``scoring`` on calibration."""
    X = np.vstack([X_train, X_calibration])
    y = np.concatenate([y_train, y_calibration])
    fold = PredefinedSplit(np.r_[-np.ones(len(y_train)), np.zeros(len(y_calibration))])
    rs = RandomizedSearchCV(obj, space, n_iter=N_ITER, scoring=scoring, cv=fold,
                            refit=False, random_state=SEED).fit(X, y)
    return clone(obj).set_params(**rs.best_params_).fit(X_train, y_train)


def regression(name, X, y, family):
    rows = []
    X_train, X_calibration, X_test, y_train, y_calibration, y_te = split3(X, y)
    for est_name, (obj, space) in REGRESSORS.items():
        print(f"Fitting GLMAgnosticRegressor({est_name}) ...")
        gla = GLMAgnosticRegressor(obj, family=family, param_distributions=space,
                                   n_iter=N_ITER, seed=SEED)
        _, gla_time = timed(gla.fit, X_train, y_train,
                            X_calib=X_calibration, y_calib=y_calibration)
        print("Elapsed", gla_time)
        print("Benchmarking with other methods...")
        fitted = {
            "default": timed(clone(obj).fit, X_train, y_train),
            "conv": timed(conventional_selection, obj, space, "neg_mean_squared_error",
                          X_train, y_train, X_calibration, y_calibration),
            "glmagnostic": (gla.estimator_, gla_time),
        }
        print(f"Inference for GLMAgnosticRegressor({est_name}) ...")
        for how, (est, fit_time) in fitted.items():
            dist = FAMILIES[family]()
            mu, predict_time = timed(est.predict, X_test)
            rows.append({"dataset": name, "family": family, "estimator": est_name,
                         "selection": how,
                         "test_loglik/n": dist.loglik(y_te, mu) / len(y_te),
                         "test_RMSE": mean_squared_error(y_te, mu) ** 0.5,
                         "fit_time_s": fit_time, "predict_time_s": predict_time})
        print("Elapsed", sum(row["predict_time_s"] for row in rows[-len(fitted):]))
    return rows


def classification(name, X, y):
    rows = []
    X_train, X_calibration, X_test, y_train, y_calibration, y_te = split3(X, y, stratify=True)
    for est_name, (obj, space) in CLASSIFIERS.items():
        print(f"Fitting GLMAgnosticClassifier({est_name}) ...")
        gla = GLMAgnosticClassifier(obj, param_distributions=space,
                                    n_iter=N_ITER, seed=SEED)
        _, gla_time = timed(gla.fit, X_train, y_train,
                            X_calib=X_calibration, y_calib=y_calibration)
        print("Elapsed", gla_time)
        print("Benchmarking with other methods...")
        fitted = {
            "default": timed(clone(obj).fit, X_train, y_train),
            "conv": timed(conventional_selection, obj, space, "accuracy",
                          X_train, y_train, X_calibration, y_calibration),
            "glmagnostic": (gla.estimator_, gla_time),
        }
        print(f"Inference for GLMAgnosticClassifier({est_name}) ...")
        for how, (est, fit_time) in fitted.items():
            p, predict_time = timed(est.predict_proba, X_test)
            ll = Categorical(labels=est.classes_).loglik(y_te, p)
            rows.append({"dataset": name, "family": "categorical",
                         "estimator": est_name, "selection": how,
                         "test_loglik/n": ll / len(y_te),
                         "test_accuracy": accuracy_score(y_te, est.predict(X_test)),
                         "fit_time_s": fit_time, "predict_time_s": predict_time})
        print("Elapsed", sum(row["predict_time_s"] for row in rows[-len(fitted):]))
    return rows


def finite_difference_demo():
    """Continuous hyperparameters optimised by L-BFGS-B (finite differences)."""
    X, y = load_diabetes(return_X_y=True)
    X_train, X_calibration, X_test, y_train, y_calibration, y_te = split3(X, y)
    obj = make_pipeline(StandardScaler(), KernelRidge(kernel="rbf"))
    space = {"kernelridge__alpha": (1e-3, 10.0, "log"),
             "kernelridge__gamma": (1e-4, 1.0, "log")}
    out = []
    for method in ("L-BFGS-B", "Nelder-Mead", "Powell"):
        print(f"Fitting {method} in finite_difference_demo() ...")
        gla = GLMAgnosticRegressor(obj, family="gamma", param_distributions=space,
                                   method=method, n_iter=60)
        _, fit_time = timed(gla.fit, X_train, y_train,
                            X_calib=X_calibration, y_calib=y_calibration)
        print("Elapsed", fit_time)
        out.append({"method": method, "evals": len(gla.results_), "fit_time_s": fit_time,
                    "calib_loglik/n": gla.best_score_ / len(y_calibration),
                    "test_loglik/n": gla.loglik(X_test, y_te) / len(y_te),
                    **{k.split("__")[1]: round(v, 5) for k, v in gla.best_params_.items()}})
    return pd.DataFrame(out)


def plot(res, metric, title, path, log=False):
    """One panel per dataset, one row per estimator, one marker per method."""
    groups = list(res.groupby(["dataset", "family"], sort=False))
    fig, axes = plt.subplots(2, 3, figsize=(11, 5), sharex=log, sharey=True,
                             layout="constrained")
    for ax, ((dataset, family), g) in zip(axes.flat, groups):
        piv = g.pivot(index="estimator", columns="selection", values=metric)
        ax.hlines(piv.index, piv.min(axis=1), piv.max(axis=1), color="#d9d9d9", zorder=1)
        for how, color in COLORS.items():
            ax.scatter(piv[how], piv.index, s=SIZES[how], color=color, marker=MARKERS[how],
                       edgecolor="white", label=how, zorder=2)
        ax.set_title(f"{dataset} ({family})", fontsize=10)
        if log:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter("{x:g}")
        else:
            ax.locator_params(axis="x", nbins=5)
        ax.margins(x=0.1, y=0.25)
        ax.grid(axis="x", color="#eeeeee")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle(title)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), ncol=3, frameon=False,
               loc="outside lower center")
    plt.show()
    #fig.savefig(path, dpi=150)
    #plt.close(fig)


if __name__ == "__main__":

    pd.set_option("display.width", 200, "display.precision", 4)

    rows = []

    start = perf_counter()

    Xd, yd = load_diabetes(return_X_y=True)
    print("\n\n Fitting diabetes dataset with 'gaussian' family...")
    rows += regression("diabetes", Xd, yd, "gaussian")
    print("\n\n Fitting diabetes dataset with 'gamma' family...")
    rows += regression("diabetes", Xd, yd, "gamma")
    print("\n\n Fitting diabetes dataset with 'inverse_gaussian' family...")
    rows += regression("diabetes", Xd, yd, "inverse_gaussian")

    print("Elapsed", perf_counter() - start)

    for name, loader in [("breast_cancer", load_breast_cancer),
                         ("wine", load_wine), ("digits", load_digits)]:
        print(f"\n\n Fitting {name}...")
        rows += classification(name, *loader(return_X_y=True))

    res = pd.DataFrame(rows)
    res.to_csv("results_sklearn_datasets.csv", index=False)
    print(res.to_string(index=False))
    print("\nWins (test loglik) of glmagnostic vs conventional selection:")

    piv = res.pivot_table(index=["dataset", "family", "estimator"],
                          columns="selection", values="test_loglik/n")
    print(f"{(piv['glmagnostic'] >= piv['conv'] - 1e-12).sum()} / {len(piv)}")
    print("\nFinite-difference / derivative-free optimisation (KernelRidge, Gamma):")
    opt = finite_difference_demo()
    opt.to_csv("results_optimizers.csv", index=False)
    print(opt.to_string(index=False))

    plot(res, "test_loglik/n", "Test log-likelihood per observation (higher is better)",
         "test_loglik.png")
    plot(res, "fit_time_s", "Fit time in seconds (log scale, lower is better)",
         "fit_time.png", log=True)
```

    
    
     Fitting diabetes dataset with 'gaussian' family...
    Fitting GLMAgnosticRegressor(RandomForest) ...



    RandomForestRegressor:   0%|          | 0/25 [00:00<?, ?fit/s]


    Elapsed 11.540999992000252
    Benchmarking with other methods...
    Inference for GLMAgnosticRegressor(RandomForest) ...
    Elapsed 0.07250481399933051
    Fitting GLMAgnosticRegressor(ExtraTrees) ...



    ExtraTreesRegressor:   0%|          | 0/25 [00:00<?, ?fit/s]


    Elapsed 6.3195829699998285
    Benchmarking with other methods...
    Inference for GLMAgnosticRegressor(ExtraTrees) ...
    Elapsed 0.0609475460005342
    Fitting GLMAgnosticRegressor(HistGB) ...



    HistGradientBoostingRegressor:   0%|          | 0/25 [00:00<?, ?fit/s]


    Elapsed 3.8631947049998416
    Benchmarking with other methods...
    Inference for GLMAgnosticRegressor(HistGB) ...
    Elapsed 0.013221597000665497
    
    
     Fitting diabetes dataset with 'gamma' family...
    Fitting GLMAgnosticRegressor(RandomForest) ...



    RandomForestRegressor:   0%|          | 0/25 [00:00<?, ?fit/s]


    Elapsed 9.462526826000612
    Benchmarking with other methods...
    Inference for GLMAgnosticRegressor(RandomForest) ...
    Elapsed 0.05629869899894402
    Fitting GLMAgnosticRegressor(ExtraTrees) ...



    ExtraTreesRegressor:   0%|          | 0/25 [00:00<?, ?fit/s]


    Elapsed 6.372704764000446
    Benchmarking with other methods...
    Inference for GLMAgnosticRegressor(ExtraTrees) ...
    Elapsed 0.05725007299861318
    Fitting GLMAgnosticRegressor(HistGB) ...



    HistGradientBoostingRegressor:   0%|          | 0/25 [00:00<?, ?fit/s]


    Elapsed 3.0934671920003893
    Benchmarking with other methods...
    Inference for GLMAgnosticRegressor(HistGB) ...
    Elapsed 0.010325854998882278
    
    
     Fitting diabetes dataset with 'inverse_gaussian' family...
    Fitting GLMAgnosticRegressor(RandomForest) ...



    RandomForestRegressor:   0%|          | 0/25 [00:00<?, ?fit/s]


    Elapsed 8.276112935999663
    Benchmarking with other methods...
    Inference for GLMAgnosticRegressor(RandomForest) ...
    Elapsed 0.05667743599951791
    Fitting GLMAgnosticRegressor(ExtraTrees) ...



    ExtraTreesRegressor:   0%|          | 0/25 [00:00<?, ?fit/s]


    Elapsed 5.113001581999924
    Benchmarking with other methods...
    Inference for GLMAgnosticRegressor(ExtraTrees) ...
    Elapsed 0.0586417189997519
    Fitting GLMAgnosticRegressor(HistGB) ...



    HistGradientBoostingRegressor:   0%|          | 0/25 [00:00<?, ?fit/s]


    Elapsed 3.0731943130003856
    Benchmarking with other methods...
    Inference for GLMAgnosticRegressor(HistGB) ...
    Elapsed 0.010209905998635804
    Elapsed 116.13498534799965
    
    
     Fitting breast_cancer...
    Fitting GLMAgnosticClassifier(RandomForest) ...



    RandomForestClassifier:   0%|          | 0/25 [00:00<?, ?fit/s]


    Elapsed 18.427683932000036
    Benchmarking with other methods...
    Inference for GLMAgnosticClassifier(RandomForest) ...
    Elapsed 0.04256296699986706
    Fitting GLMAgnosticClassifier(ExtraTrees) ...



    ExtraTreesClassifier:   0%|          | 0/25 [00:00<?, ?fit/s]


    Elapsed 8.265728984999441
    Benchmarking with other methods...
    Inference for GLMAgnosticClassifier(ExtraTrees) ...
    Elapsed 0.04329643399978522
    Fitting GLMAgnosticClassifier(HistGB) ...



    HistGradientBoostingClassifier:   0%|          | 0/25 [00:00<?, ?fit/s]


    Elapsed 5.816691991999505
    Benchmarking with other methods...
    Inference for GLMAgnosticClassifier(HistGB) ...
    Elapsed 0.009521332000986149
    
    
     Fitting wine...
    Fitting GLMAgnosticClassifier(RandomForest) ...



    RandomForestClassifier:   0%|          | 0/25 [00:00<?, ?fit/s]


    Elapsed 9.755195247000302
    Benchmarking with other methods...
    Inference for GLMAgnosticClassifier(RandomForest) ...
    Elapsed 0.044158504000733956
    Fitting GLMAgnosticClassifier(ExtraTrees) ...



    ExtraTreesClassifier:   0%|          | 0/25 [00:00<?, ?fit/s]


    Elapsed 7.277768085999924
    Benchmarking with other methods...
    Inference for GLMAgnosticClassifier(ExtraTrees) ...
    Elapsed 0.045422711000355775
    Fitting GLMAgnosticClassifier(HistGB) ...



    HistGradientBoostingClassifier:   0%|          | 0/25 [00:00<?, ?fit/s]


    Elapsed 5.1520855509998
    Benchmarking with other methods...
    Inference for GLMAgnosticClassifier(HistGB) ...
    Elapsed 0.010499875999812502
    
    
     Fitting digits...
    Fitting GLMAgnosticClassifier(RandomForest) ...



    RandomForestClassifier:   0%|          | 0/25 [00:00<?, ?fit/s]


    Elapsed 29.48328699099966
    Benchmarking with other methods...
    Inference for GLMAgnosticClassifier(RandomForest) ...
    Elapsed 0.09144426000057138
    Fitting GLMAgnosticClassifier(ExtraTrees) ...



    ExtraTreesClassifier:   0%|          | 0/25 [00:00<?, ?fit/s]


    Elapsed 17.588038493000568
    Benchmarking with other methods...
    Inference for GLMAgnosticClassifier(ExtraTrees) ...
    Elapsed 0.07438375799847563
    Fitting GLMAgnosticClassifier(HistGB) ...



    HistGradientBoostingClassifier:   0%|          | 0/25 [00:00<?, ?fit/s]


    Elapsed 84.3044978959997
    Benchmarking with other methods...
    Inference for GLMAgnosticClassifier(HistGB) ...
    Elapsed 0.24736414099879767
          dataset           family    estimator   selection  test_loglik/n  test_RMSE  fit_time_s  predict_time_s  test_accuracy
         diabetes         gaussian RandomForest     default        -5.3660    51.7831      0.6069          0.0199            NaN
         diabetes         gaussian RandomForest        conv        -5.3863    52.8426      8.1130          0.0271            NaN
         diabetes         gaussian RandomForest glmagnostic        -5.3863    52.8426     11.5410          0.0255            NaN
         diabetes         gaussian   ExtraTrees     default        -5.3788    52.4475      0.3459          0.0228            NaN
         diabetes         gaussian   ExtraTrees        conv        -5.4327    55.3546      5.1450          0.0172            NaN
         diabetes         gaussian   ExtraTrees glmagnostic        -5.4327    55.3546      6.3196          0.0210            NaN
         diabetes         gaussian       HistGB     default        -5.3474    50.8277      0.1344          0.0028            NaN
         diabetes         gaussian       HistGB        conv        -5.3665    51.8070      5.2297          0.0052            NaN
         diabetes         gaussian       HistGB glmagnostic        -5.3665    51.8070      3.8632          0.0052            NaN
         diabetes            gamma RandomForest     default        -5.3346    51.7831      0.9644          0.0191            NaN
         diabetes            gamma RandomForest        conv        -5.3550    52.8426      8.1172          0.0191            NaN
         diabetes            gamma RandomForest glmagnostic        -5.3550    52.8426      9.4625          0.0180            NaN
         diabetes            gamma   ExtraTrees     default        -5.3259    52.4475      0.3442          0.0212            NaN
         diabetes            gamma   ExtraTrees        conv        -5.4026    55.3546      4.7165          0.0171            NaN
         diabetes            gamma   ExtraTrees glmagnostic        -5.3464    52.7243      6.3727          0.0190            NaN
         diabetes            gamma       HistGB     default        -5.2950    50.8277      0.0782          0.0026            NaN
         diabetes            gamma       HistGB        conv        -5.3288    51.8070      4.6017          0.0052            NaN
         diabetes            gamma       HistGB glmagnostic        -5.2525    49.6496      3.0935          0.0026            NaN
         diabetes inverse_gaussian RandomForest     default        -5.4270    51.7831      0.6341          0.0197            NaN
         diabetes inverse_gaussian RandomForest        conv        -5.4469    52.8426      9.9299          0.0193            NaN
         diabetes inverse_gaussian RandomForest glmagnostic        -5.4469    52.8426      8.2761          0.0177            NaN
         diabetes inverse_gaussian   ExtraTrees     default        -5.4163    52.4475      0.5610          0.0209            NaN
         diabetes inverse_gaussian   ExtraTrees        conv        -5.4916    55.3546      5.8692          0.0174            NaN
         diabetes inverse_gaussian   ExtraTrees glmagnostic        -5.4413    52.7243      5.1130          0.0204            NaN
         diabetes inverse_gaussian       HistGB     default        -5.3777    50.8277      0.0764          0.0026            NaN
         diabetes inverse_gaussian       HistGB        conv        -5.4144    51.8070      3.0681          0.0051            NaN
         diabetes inverse_gaussian       HistGB glmagnostic        -5.3255    49.6496      3.0732          0.0025            NaN
    breast_cancer      categorical RandomForest     default        -0.0829        NaN      0.4583          0.0142         0.9649
    breast_cancer      categorical RandomForest        conv        -0.1301        NaN     17.7831          0.0140         0.9474
    breast_cancer      categorical RandomForest glmagnostic        -0.0790        NaN     18.4277          0.0144         0.9649
    breast_cancer      categorical   ExtraTrees     default        -0.0794        NaN      0.2555          0.0155         0.9737
    breast_cancer      categorical   ExtraTrees        conv        -0.1574        NaN      6.8257          0.0135         0.9474
    breast_cancer      categorical   ExtraTrees glmagnostic        -0.0675        NaN      8.2657          0.0143         0.9737
    breast_cancer      categorical       HistGB     default        -0.0388        NaN      0.3379          0.0030         0.9737
    breast_cancer      categorical       HistGB        conv        -0.0325        NaN      4.8497          0.0028         0.9912
    breast_cancer      categorical       HistGB glmagnostic        -0.0412        NaN      5.8167          0.0037         0.9912
             wine      categorical RandomForest     default        -0.1372        NaN      0.3178          0.0177         0.9722
             wine      categorical RandomForest        conv        -0.1624        NaN      8.5391          0.0138         0.9722
             wine      categorical RandomForest glmagnostic        -0.1330        NaN      9.7552          0.0127         0.9722
             wine      categorical   ExtraTrees     default        -0.1464        NaN      0.2304          0.0164         0.9722
             wine      categorical   ExtraTrees        conv        -0.1559        NaN      5.8330          0.0126         0.9722
             wine      categorical   ExtraTrees glmagnostic        -0.1346        NaN      7.2778          0.0165         0.9722
             wine      categorical       HistGB     default        -0.1095        NaN      0.1126          0.0043         0.9722
             wine      categorical       HistGB        conv        -0.1749        NaN      3.6653          0.0031         0.9722
             wine      categorical       HistGB glmagnostic        -0.1749        NaN      5.1521          0.0032         0.9722
           digits      categorical RandomForest     default        -0.3023        NaN      0.7589          0.0331         0.9944
           digits      categorical RandomForest        conv        -0.3214        NaN     30.2692          0.0283         0.9917
           digits      categorical RandomForest glmagnostic        -0.2570        NaN     29.4833          0.0301         0.9667
           digits      categorical   ExtraTrees     default        -0.2833        NaN      0.5335          0.0252         0.9917
           digits      categorical   ExtraTrees        conv        -0.3554        NaN     17.0210          0.0225         0.9917
           digits      categorical   ExtraTrees glmagnostic        -0.2149        NaN     17.5880          0.0267         0.9889
           digits      categorical       HistGB     default        -0.0714        NaN      3.6355          0.0437         0.9694
           digits      categorical       HistGB        conv        -0.0564        NaN     90.1312          0.0988         0.9778
           digits      categorical       HistGB glmagnostic        -0.0418        NaN     84.3045          0.1048         0.9861
    
    Wins (test loglik) of glmagnostic vs conventional selection:
    17 / 18
    
    Finite-difference / derivative-free optimisation (KernelRidge, Gamma):
    Fitting L-BFGS-B in finite_difference_demo() ...



    Pipeline: 0fit [00:00, ?fit/s]


    Elapsed 1.2678451689998838
    Fitting Nelder-Mead in finite_difference_demo() ...



    Pipeline: 0fit [00:00, ?fit/s]


    Elapsed 4.5099255960003575
    Fitting Powell in finite_difference_demo() ...



    Pipeline: 0fit [00:00, ?fit/s]


    Elapsed 1.964877329999581
         method  evals  fit_time_s  calib_loglik/n  test_loglik/n  alpha  gamma
       L-BFGS-B     42      1.2678         -5.3348        -5.3154 0.3033 0.0091
    Nelder-Mead     60      4.5099         -5.3348        -5.3154 0.3033 0.0091
         Powell     42      1.9649         -5.3348        -5.3163 0.3409 0.0097



```python
def plot(res, metric, title, path, log=False):
    """One panel per dataset, one row per estimator, one marker per method."""
    groups = list(res.groupby(["dataset", "family"], sort=False))
    fig, axes = plt.subplots(2, 3, figsize=(11, 5), sharex=log, sharey=True,
                             layout="constrained")
    for ax, ((dataset, family), g) in zip(axes.flat, groups):
        piv = g.pivot(index="estimator", columns="selection", values=metric)
        ax.hlines(piv.index, piv.min(axis=1), piv.max(axis=1), color="#d9d9d9", zorder=1)
        for how, color in COLORS.items():
            ax.scatter(piv[how], piv.index, s=SIZES[how], color=color, marker=MARKERS[how],
                       edgecolor="white", label=how, zorder=2)
        ax.set_title(f"{dataset} ({family})", fontsize=10)
        if log:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter("{x:g}")
        else:
            ax.locator_params(axis="x", nbins=5)
        ax.margins(x=0.1, y=0.25)
        ax.grid(axis="x", color="#eeeeee")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle(title)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), ncol=3, frameon=False,
               loc="outside lower center")
    plt.show()
    #fig.savefig(path, dpi=150)
    #plt.close(fig)

plot(res, "test_loglik/n", "Test log-likelihood per observation (higher is better)",
      "test_loglik.png")
plot(res, "fit_time_s", "Fit time in seconds (log scale, lower is better)",
      "fit_time.png", log=True)
```


    
![image-title-here]({{base}}/images/2026-12-26/2026-12-26-GLMagnostic_2_0.png){:class="img-responsive"}
    



    
![image-title-here]({{base}}/images/2026-12-26/2026-12-26-GLMagnostic_2_1.png){:class="img-responsive"}
    

