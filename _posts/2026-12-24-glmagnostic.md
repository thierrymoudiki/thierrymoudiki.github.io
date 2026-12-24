---
layout: post
title: "Maximum likelihood for any Machine Learning model, with hyperparameters as the parameters: a suggestion for a generalization of GLMs"
description: "Take the likelihoods of glmnet, replace the linear predictor by the predictions of any model, and evaluate them on held-out data. The hyperparameters become the parameters to estimate, and tuning becomes maximum likelihood."
date: 2026-12-24
categories: [R, Python]
comments: true
---

[`glmnet`](https://glmnet.stanford.edu/articles/glmnet.html) and Generalized Linear Models (GLMs) do maximize a penalized likelihood that depends on a linear predictor

$$
\eta = \beta_0 + x^\top\beta.
$$

But **What if we replaced this linear predictor with the predictions of an arbitrary model: a random forest, a support vector machine, a neural network, or any other learning algorithm for Poisson, binomial, multinomial, Gaussian, or Cox responses?**

That's the idea behind this post.

In this setting, with arbitrary Machine Learning models, there are no longer regression coefficients $$\beta$$ to estimate, but the model hyperparameters **can be estimated by penalized maximum likelihood**, as described below.

This post focuses on the underlying ideas rather than providing a complete theoretical treatment.

# 1. Avoiding a degenerate likelihood

Machine learning models are often flexible enough to fit the training data almost perfectly. This can lead to a degenerate likelihood, which tends to infinity as the residual variance approaches zero. The `glmnet` regularization path avoids this problem by penalizing the regression coefficients, which prevents the model from being degenerate and help for generalization.  

Here, in the context of arbitrary models, there are obviously no regression coefficients to be penalized. Instead, I adopt a data-splitting strategy (stratified or with [https://thierrymoudiki.github.io/blog/2024/01/22/python/nnetsauce-subsampling](https://thierrymoudiki.github.io/blog/2024/01/22/python/nnetsauce-subsampling)) for likelihood evaluation. The procedure is as follows:

1. A **proper training set** $$D_1$$, on which the model is trained using hyperparameters $$\theta$$, producing a fitted model $$\hat f_\theta$$.
2. A **calibration set** $$D_2$$, containing $$n$$ observations, on which the likelihood is evaluated.

The likelihood is therefore a function of the hyperparameters, and the estimation problem becomes

$$
\max_{\theta} \; \ell(\hat f_\theta; D_2).
$$

We denote the maximizer by $$\hat\theta$$.

The key idea is that the likelihood is deliberately biased, by being evaluated away from the training data. The data split hence effectively plays the role of a regularization mechanism, preventing the optimizer from simply selecting a model that memorizes the training observations.

The following figure illustrates this idea for a support vector machine fitted to the diabetes dataset. It shows the log-likelihood as a function of the kernel parameter $$\gamma$$.

![Log-likelihood on the training and calibration sets, as a function of gamma]({{base}}/images/2026-12-24/2026-12-24-image1.png){:class="img-responsive"}

The training likelihood favors a model that has essentially memorized $$D_1$$. The calibration likelihood, in contrast, reaches its maximum at a different value of $$\gamma$$.

The next section describes the likelihood functions for different response distributions, which are used to evaluate the calibration likelihood in the context of arbitrary models.

# 2. Likelihood functions for different response distributions

Here, all sums are taken over the observations in the calibration set $$D_2$$.

## Gaussian

The model predicts the conditional mean of the response, $$\hat f_\theta(x)$$. Maximizing the Gaussian likelihood with respect to $$\theta$$ is equivalent to solving

$$
\min_{\theta} \; \frac{1}{2n}
\sum_{i=1}^n
\left(y_i-\hat f_\theta(x_i)\right)^2.
$$

## Binomial

For binary responses, the model predicts the probability $$\hat p_\theta(x)$$ that $$y=1$$. The objective is

$$
\max_{\theta} \; \frac{1}{n}\sum_{i=1}^n
\left[
y_i\log\hat p_\theta(x_i)
+
(1-y_i)\log\left(1-\hat p_\theta(x_i)\right)
\right].
$$

This is precisely the binomial log-likelihood used by `glmnet`, with the linear predictor defined as

$$
\eta =
\log\left(
\frac{\hat p_\theta(x)}
{1-\hat p_\theta(x)}
\right).
$$

## Multinomial

For a response with $$K$$ classes, the model predicts a probability $$\hat p_{\theta,k}(x)$$ for each class $$k=1,\ldots,K$$.

Let $$y_{ik}=1$$ if observation $$i$$ belongs to class $$k$$, and $$0$$ otherwise. The objective becomes

$$
\max_{\theta} \; \frac{1}{n}
\sum_{i=1}^n\sum_{k=1}^K
y_{ik}\log\hat p_{\theta,k}(x_i).
$$

## Poisson

For count data, the model predicts the conditional mean $$\hat\mu_\theta(x)>0$$. We maximize

$$
\max_{\theta} \; \frac{1}{n}\sum_{i=1}^n
\left[
y_i\log\hat\mu_\theta(x_i)
-
\hat\mu_\theta(x_i)
\right].
$$

## Cox

For survival analysis, the model predicts a log-hazard ratio $$\hat f_\theta(x)$$.

Let $$t_i$$ denote the observed time and let $$\delta_i=1$$ indicate an event, with $$\delta_i=0$$ indicating censoring. We maximize the Cox partial log-likelihood:

$$
\max_{\theta} \; \frac{1}{n}
\sum_{i:\delta_i=1}
\left[
\hat f_\theta(x_i)
-
\log
\sum_{j:t_j\geq t_i}
\exp\left(\hat f_\theta(x_j)\right)
\right].
$$

When event times are tied, this expression corresponds to Breslow's approximation.

The next section describes how hyperparameter tuning can be incorporated into the estimation procedure itself, rather than being treated as an outer optimization loop.

# 3. Hyperparameter tuning becomes part of the estimation procedure

Hyperparameter tuning is generally treated as an outer optimization loop (see for example [https://thierrymoudiki.github.io/blog/2023/08/27/r/misc/crossvalidation-boxplots](https://thierrymoudiki.github.io/blog/2023/08/27/r/misc/crossvalidation-boxplots), [https://thierrymoudiki.github.io/blog/2026/07/26/r/GPopt](https://thierrymoudiki.github.io/blog/2026/07/26/r/GPopt) and [https://thierrymoudiki.github.io/blog/2026/01/21/python/GPopt-for-ML](https://thierrymoudiki.github.io/blog/2026/01/21/python/GPopt-for-ML)).

Here, **tuning becomes part of the estimation procedure itself**. The idea is somewhat related to Gaussian processes, where kernel hyperparameters are also estimated by maximizing a likelihood, with an important distinction here: the likelihood considered in this context is evaluated on held-out data.

In general, and this point crucial, there is no closed-form expression for the gradient with respect to the hyperparameters. Two possible optimization strategies are:

- **Derivative-free optimization**, such as Nelder–Mead or Bayesian optimization, which only requires evaluations of the objective function.
- Numerical **Gradient-based optimization**, using finite differences to approximate the derivatives:

$$
\frac{\partial \ell}{\partial \theta_j}
\approx
\frac{
\ell(\hat f_{\theta+h e_j};D_2)
-
\ell(\hat f_{\theta-h e_j};D_2)
}{2h},
$$

where $$e_j$$ is the $$j$$-th canonical unit vector.

Each objective evaluation requires fitting a new model. **Hence, this approach is most attractive when the learner is relatively inexpensive to train and the number of continuous hyperparameters is relatively small**. This is the cost to pay (we can't have everything at 0 cost, or can we?) for _avoiding_ (a conjecture) the cross-validation outer loop. The timings of both approaches will tell which one is more efficient in practice.

