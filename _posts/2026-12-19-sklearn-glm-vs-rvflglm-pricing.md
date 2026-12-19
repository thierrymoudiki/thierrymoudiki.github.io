---
layout: post
title: "Pricing with sklearn GLMs vs GPopt-tuned `rvflglm`; a nonlinear glm model with heterogenous effects"
description: "Pricing with sklearn GLMs vs GPopt-tuned `rvflglm`; a nonlinear glm model with heterogenous effects"
date: 2026-12-19
categories: [R, Python]
comments: true
---


# Pricing with sklearn GLMs vs GPopt-tuned `rvflglm`; a nonlinear glm model with heterogenous effects

GLMs are the workhorse of insurance pricing: an exponential-family response, a log link, exposure weights, and coefficients an actuary can read. Their weakness is shape.

[`rvflglm`](https://github.com/Techtonique/rvflglm) (the R version is here: [https://github.com/Techtonique/rvflglm_r](https://github.com/Techtonique/rvflglm_r)) keeps the GLM and widens its inputs. A fixed random hidden layer (Random Vector Functional Link) feeds a penalised GLM head:

```
z(x) = standardised x      H(x) = tanh(z W + b)      # W, b random, frozen
eta  = [z, H(x), 1] · beta     mu = g⁻¹(eta)          # only beta is trained
```

- **Still a GLM in `beta`.** Same families (Poisson, Gamma, Tweedie, ...), same log link, same exposure weights. The penalised loss is convex, and Fisher scoring fits it in a few iterations.
- **Nonlinearity without _explicit_, manual feature engineering, in the spirit of [https://www.mdpi.com/2227-9091/6/1/22](https://www.mdpi.com/2227-9091/6/1/22).** The direct link `z` keeps the plain GLM inside the model.
- **Explainable, with heterogeneity of effects.** Explanations are exact, computed by autodiff (just like artificial neural networks, see [JAX autodiff](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html), and JAX makes it amenable to GPU for huge (and it's worth emphasizing in this era, in which we love shiny new objects) data) rather than approximated by a post-hoc surrogate: per-policy local effects (for one-hot levels, exact switches against a reference level) and average effects with delta-method standard errors. The model also shows *how much each effect varies across policies*, whereas a GLM coefficient gives one number per factor. `rvflglm` shows, for instance, that driver age raises the premium for some profiles and lowers it for others, and which policies drive that. In regulated businesses, where a tariff has to be justified to supervisors, auditors and customers, this means the model can say what each factor does, for whom, and how sure it is.
- **scikit-learn API.** `fit(X, y, sample_weight=exposure)`, `predict`, `clone`, pipelines.

Its hyperparameters (number of hidden units, ridge penalty, weight scale, inputs per unit) are tuned here by Bayesian optimisation with [Techtonique](https://github.com/Techtonique)'s [`GPopt`](https://github.com/Techtonique/GPopt), on a validation split of the training set only.

This notebook compares scikit-learn's GLMs and GPopt-tuned `rvflglm` on **out-of-sample pure premium** (exposure-weighted RMSE and MAE on a held-out test set), and closes each section with a heterogeneity plot of `rvflglm`'s effects on the test set (one dot per policy, coloured by the factor's value):

1. the French MTPL data of the [scikit-learn Tweedie example](https://scikit-learn.org/stable/auto_examples/linear_model/plot_tweedie_regression_insurance_claims.html), with the example's own GLMs and preprocessing as the baselines;
2. a simulated portfolio whose risk is clearly nonlinear (age curves, a bonus-malus kink, an interaction). Because I suspect that most of the public benchmark datasets used before the Machine Learning era purposedly fit a linear pattern.

What to expect: when the true risk is close to log-linear, `rvflglm` behaves like a well-specified GLM (except, it captures heterogeneity). Its advantage grows with how far the risk is from GLM-shaped, and it gets there without hand-built features.


```
!pip install rvflglm GPopt
```


```
import numpy as np
import pandas as pd
import GPopt as gp
from sklearn.datasets import fetch_openml
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import GammaRegressor, PoissonRegressor, TweedieRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_tweedie_deviance
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, OneHotEncoder, StandardScaler
from rvflglm import RVFLTweedieRegressor

POWER = 1.9  # Tweedie power used in the scikit-learn example
```

Two helpers: GPopt tuning of `RVFLTweedieRegressor` on a validation split of the training set (objective: exposure-weighted Tweedie deviance), and exposure-weighted test scores.


```
def tune_rvfl(X, y, w, n_max=100_000, n_init=10, n_iter=15, seed=123):
    """Tune n_hidden, log10(alpha), weight_scale, max_inputs_per_unit with GPopt; refit on all of X."""
    idx = np.random.default_rng(seed).permutation(len(X))[:n_max]
    X_fit, X_val, y_fit, y_val, w_fit, w_val = train_test_split(
        X.iloc[idx], y[idx], w[idx], test_size=0.3, random_state=seed)

    def make(x):
        return RVFLTweedieRegressor(power=POWER, n_hidden=int(x[0]), alpha=10 ** x[1],
                                    weight_scale=x[2], max_inputs_per_unit=int(round(x[3])),
                                    hidden_inputs="continuous", compute_covariance=False)

    def objective(x):
        y_pred = make(x).fit(X_fit, y_fit, sample_weight=w_fit).predict(X_val)
        return mean_tweedie_deviance(y_val, y_pred, sample_weight=w_val, power=POWER)

    opt = gp.GPOpt(lower_bound=np.array([10, -6, 0.5, 1]), upper_bound=np.array([300, -1, 4, 3]),
                   objective_func=objective, n_init=n_init, n_iter=n_iter, seed=seed)
    opt.optimize(verbose=1)
    print("best:", dict(zip(["n_hidden", "log10_alpha", "weight_scale", "max_inputs_per_unit"],
                            np.round(opt.x_min, 3).tolist())))
    return make(opt.x_min).fit(X, y, sample_weight=w)


def scores(y_true, predictions, w):
    """Exposure-weighted out-of-sample RMSE and MAE, one row per model."""
    return pd.DataFrame({name: {"RMSE": np.sqrt(mean_squared_error(y_true, y_pred, sample_weight=w)),
                                "MAE": mean_absolute_error(y_true, y_pred, sample_weight=w),
                                "Predicted / observed total": np.sum(y_pred * w) / np.sum(y_true * w)}
                         for name, y_pred in predictions.items()}).T.round(3)
```

## 1. French Motor Third-Party Liability Claims

Data loading and preprocessing follow the scikit-learn example.


```
def load_mtpl2(n_samples=None):
    df_freq = fetch_openml(data_id=41214, as_frame=True).data
    df_freq["IDpol"] = df_freq["IDpol"].astype(int)
    df_freq.set_index("IDpol", inplace=True)
    df_sev = fetch_openml(data_id=41215, as_frame=True).data
    df_sev = df_sev.groupby("IDpol").sum()
    df = df_freq.join(df_sev, how="left")
    df["ClaimAmount"] = df["ClaimAmount"].fillna(0)
    for column_name in df.columns[[t is object for t in df.dtypes.values]]:
        df[column_name] = df[column_name].str.strip("'")
    return df.iloc[:n_samples]


df = load_mtpl2()
df.loc[(df["ClaimAmount"] == 0) & (df["ClaimNb"] >= 1), "ClaimNb"] = 0
df["ClaimNb"] = df["ClaimNb"].clip(upper=4)
df["Exposure"] = df["Exposure"].clip(upper=1)
df["ClaimAmount"] = df["ClaimAmount"].clip(upper=200000)
df["PurePremium"] = df["ClaimAmount"] / df["Exposure"]
df["Frequency"] = df["ClaimNb"] / df["Exposure"]
df["AvgClaimAmount"] = df["ClaimAmount"] / np.fmax(df["ClaimNb"], 1)

column_trans = ColumnTransformer(
    [("binned_numeric", KBinsDiscretizer(n_bins=10, random_state=0), ["VehAge", "DrivAge"]),
     ("onehot_categorical", OneHotEncoder(), ["VehBrand", "VehPower", "VehGas", "Region", "Area"]),
     ("passthrough_numeric", "passthrough", ["BonusMalus"]),
     ("log_scaled_numeric", make_pipeline(FunctionTransformer(np.log), StandardScaler()), ["Density"])],
    remainder="drop")
X = column_trans.fit_transform(df)

# rvflglm gets the continuous factors as such (its random hidden layer builds the nonlinearities)
Z = pd.get_dummies(df[["VehAge", "DrivAge", "VehPower", "BonusMalus", "Density",
                       "VehBrand", "VehGas", "Region", "Area"]].assign(Density=np.log(df["Density"])),
                   columns=["VehBrand", "VehGas", "Region", "Area"], dtype=float).astype(float)

df_train, df_test, X_train, X_test, Z_train, Z_test = train_test_split(df, X, Z, random_state=0)
```

sklearn GLMs, as in the example: Poisson frequency × Gamma severity, and a single Tweedie model.


```
glm_freq = PoissonRegressor(alpha=1e-4, solver="newton-cholesky").fit(
    X_train, df_train["Frequency"], sample_weight=df_train["Exposure"])

mask = df_train["ClaimAmount"] > 0
glm_sev = GammaRegressor(alpha=10.0, solver="newton-cholesky").fit(
    X_train[mask.values], df_train.loc[mask, "AvgClaimAmount"], sample_weight=df_train.loc[mask, "ClaimNb"])

glm_pure_premium = TweedieRegressor(power=POWER, alpha=0.1, solver="newton-cholesky").fit(
    X_train, df_train["PurePremium"], sample_weight=df_train["Exposure"])
```

`rvflglm` Tweedie model, tuned by GPopt.


```
rvfl_pure_premium = tune_rvfl(Z_train, df_train["PurePremium"].values, df_train["Exposure"].values)
```

    
     Creating initial design... 
    
    10/10 [██████████████████████████████] - 705s 71s/step
    
     ...Done. 
    
    
     Optimization loop... 
    
    15/15 [██████████████████████████████] - 587s 39s/step
    best: {'n_hidden': 77.601, 'log10_alpha': -5.558, 'weight_scale': 0.715, 'max_inputs_per_unit': 2.87}


Out-of-sample pure premium (test set, weighted by exposure).


```
scores(df_test["PurePremium"], {
    "sklearn Poisson × Gamma": glm_freq.predict(X_test) * glm_sev.predict(X_test),
    "sklearn Tweedie": glm_pure_premium.predict(X_test),
    "rvflglm Tweedie (GPopt)": rvfl_pure_premium.predict(Z_test),
}, df_test["Exposure"])
```





  <div id="df-ed0bed71-2735-4632-a367-7a930bfff3ba" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>RMSE</th>
      <th>MAE</th>
      <th>Predicted / observed total</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>sklearn Poisson × Gamma</th>
      <td>5667.62</td>
      <td>272.21</td>
      <td>1.01</td>
    </tr>
    <tr>
      <th>sklearn Tweedie</th>
      <td>5668.38</td>
      <td>273.12</td>
      <td>1.02</td>
    </tr>
    <tr>
      <th>rvflglm Tweedie (GPopt)</th>
      <td>5668.66</td>
      <td>272.95</td>
      <td>1.02</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-ed0bed71-2735-4632-a367-7a930bfff3ba')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-ed0bed71-2735-4632-a367-7a930bfff3ba button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-ed0bed71-2735-4632-a367-7a930bfff3ba');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>





```
"""Heterogeneity of `rvflglm` local effects on the test set: one dot per policy, coloured by covariate value."""
rvfl_pure_premium.plot_sensitivity_distribution(Z_test, top_k=20)   # sim_rvfl, S_test in section 2
```




    <Axes: title={'center': 'Per-policy local effects (ranked by heterogeneity)'}, xlabel='local effect on $\\mu$'>




    
![image-title-here]({{base}}/images/2026-12-19/2026-12-19-sklearn-glm-vs-rvflglm-pricing_13_1.png){:class="img-responsive"}
    


## 2. Simulated portfolio with nonlinear risk

Claim frequency is U-shaped in driver age, has a kink in bonus-malus and a driver age × vehicle power interaction; severity rises nonlinearly with vehicle age. Claims are compound Poisson–Gamma, so the pure premium is Tweedie-like.


```
rng = np.random.default_rng(0)
n = 200_000
sim = pd.DataFrame({"DrivAge": rng.integers(18, 90, n), "VehAge": rng.integers(0, 25, n),
                    "VehPower": rng.integers(4, 15, n), "BonusMalus": rng.integers(50, 150, n),
                    "Density": rng.normal(6, 2, n), "Area": rng.choice(list("ABCDEF"), n),
                    "Exposure": rng.uniform(0.05, 1.0, n)})

log_freq = (-2.6 + 0.9 * np.exp(-((sim.DrivAge - 18) / 8) ** 2) + 0.4 * ((sim.DrivAge - 55) / 20) ** 2
            + 0.025 * np.maximum(sim.BonusMalus - 100, 0) + 0.3 * np.sin(sim.Density)
            + 0.04 * (sim.VehPower - 9) * (sim.DrivAge < 30) + 0.2 * (sim.Area == "F"))
log_sev = 7.5 + 0.6 * np.tanh((sim.VehAge - 10) / 4) + 0.05 * sim.VehPower

claims = rng.poisson(np.exp(log_freq) * sim.Exposure)
sim["ClaimAmount"] = np.where(claims > 0, rng.gamma(2.0 * np.maximum(claims, 1), np.exp(log_sev) / 2.0), 0.0)
sim["PurePremium"] = sim["ClaimAmount"] / sim["Exposure"]

S = pd.get_dummies(sim.drop(columns=["Exposure", "ClaimAmount", "PurePremium"]),
                   columns=["Area"], dtype=float).astype(float)
S_train, S_test, sim_train, sim_test = train_test_split(S, sim, random_state=0)
```


```
sim_glm = make_pipeline(StandardScaler(), TweedieRegressor(power=POWER, alpha=1e-4, solver="newton-cholesky"))
sim_glm.fit(S_train, sim_train["PurePremium"], tweedieregressor__sample_weight=sim_train["Exposure"])

sim_rvfl = tune_rvfl(S_train, sim_train["PurePremium"].values, sim_train["Exposure"].values)

scores(sim_test["PurePremium"], {
    "sklearn Tweedie": sim_glm.predict(S_test),
    "rvflglm Tweedie (GPopt)": sim_rvfl.predict(S_test),
}, sim_test["Exposure"])
```

    
     Creating initial design... 
    
    10/10 [██████████████████████████████] - 184s 18s/step
    
     ...Done. 
    
    
     Optimization loop... 
    
    15/15 [██████████████████████████████] - 118s 8s/step
    best: {'n_hidden': 245.625, 'log10_alpha': -2.562, 'weight_scale': 2.031, 'max_inputs_per_unit': 1.125}






  <div id="df-fe9f631b-0110-474f-95eb-889fc5783898" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>RMSE</th>
      <th>MAE</th>
      <th>Predicted / observed total</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>sklearn Tweedie</th>
      <td>3437.52</td>
      <td>1440.58</td>
      <td>0.98</td>
    </tr>
    <tr>
      <th>rvflglm Tweedie (GPopt)</th>
      <td>3309.34</td>
      <td>1323.53</td>
      <td>0.98</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-fe9f631b-0110-474f-95eb-889fc5783898')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-fe9f631b-0110-474f-95eb-889fc5783898 button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-fe9f631b-0110-474f-95eb-889fc5783898');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    </div>
  </div>





```
sim_rvfl.plot_sensitivity_distribution(S_test, top_k=20)   # sim_rvfl, S_test in section 2
```




    <Axes: title={'center': 'Per-policy local effects (ranked by heterogeneity)'}, xlabel='local effect on $\\mu$'>




    
![image-title-here]({{base}}/images/2026-12-19/2026-12-19-sklearn-glm-vs-rvflglm-pricing_17_1.png){:class="img-responsive"}
    

