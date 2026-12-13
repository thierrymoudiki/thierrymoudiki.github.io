---
layout: post
title: "Survival stacking (turns right-censored data into a binary classification problem) with caretS3 classifiers vs Cox"
description: "Survival stacking (Craig, Zhong & Tibshirani, 2021) turns right-censored data into a binary classification problem. This notebook loops over untuned `caretS3` classifiers on five datasets from `survival`, and compares their test-set C-index with Cox PH on the same splits."
date: 2026-12-13-survival-stacking-caretS3
categories: [R, Python]
comments: true
---

**Survival stacking** (Craig, Zhong & Tibshirani, 2021, [arXiv:2107.13480](https://arxiv.org/abs/2107.13480))
turns right-censored data into a binary classification problem:

1. For each event time $$t_j$$, the risk set holds every subject still under observation.
2. Each subject in the risk set gives one row: covariates, time features, and label 1 if its event is at $$t_j$$.
3. Any probabilistic classifier fitted to the stacked rows gives a discrete hazard $$\hat h(t_j\mid x)$$, and
   $$\hat S(t\mid x)=\prod_{t_j\le t}(1-\hat h(t_j\mid x))$$.

This notebook loops over **untuned** [`caretS3`](https://github.com/thierrymoudiki/caretS3) classifiers on
five datasets from `survival`, and compares their **test-set C-index** with Cox PH on the same splits.

> Set the Colab runtime to **R**. Install takes a few minutes; the loop takes about 5–8 minutes.


```R
os_codename <- tryCatch(sub("VERSION_CODENAME=", "",
                            grep("^VERSION_CODENAME=", readLines("/etc/os-release"), value = TRUE)),
                        error = function(e) "jammy")
options(repos = c(CRAN = sprintf("https://packagemanager.posit.co/cran/__linux__/%s/latest", os_codename)),
        HTTPUserAgent = sprintf("R/%s R (%s)", getRversion(),
                                paste(getRversion(), R.version$platform, R.version$arch, R.version$os)),
        Ncpus = 2)
pkgs <- c("remotes", "survival", "caret", "glmnet", "randomForest", "gbm", "nnet", "ipred",
          "caTools", "rpart", "earth", "MASS")
need <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(need)) install.packages(need)
if (!requireNamespace("caretS3", quietly = TRUE))
  remotes::install_github("thierrymoudiki/caretS3@4ed6d37fa99725494d34d7ae8296f23f099f777f", upgrade = "never")

suppressPackageStartupMessages({ library(survival); library(caret); library(caretS3) })
```

## The stacker

`survstack()` takes a `coxph`-style formula. Time enters as a natural spline of log-time, and
`max_times = K` coarsens the grid to K event-time quantiles for speed. The risk score used for the
C-index is minus the restricted mean survival time over the grid.


```R
# Risk set j covers (t_{j-1}, t_j]: subjects still observed at t_j, plus events inside the interval.
stack_rows <- function(time, status, grid) {
  lower <- c(-Inf, head(grid, -1))
  do.call(rbind, lapply(seq_along(grid), function(j) {
    ev  <- status == 1 & time > lower[j] & time <= grid[j]
    idx <- which(time >= grid[j] | ev)
    data.frame(.id = idx, .tj = grid[j], .y = as.integer(ev[idx]))
  }))
}

time_basis <- function(tj, knots, bknots) {
  B <- splines::ns(log1p(tj), knots = knots, Boundary.knots = bknots)
  B <- matrix(as.numeric(B), nrow = length(tj))
  colnames(B) <- paste0(".t", seq_len(ncol(B)))
  B
}

survstack <- function(formula, data, method, ..., max_times = 50, time_df = 4, train_args = list()) {
  mf <- model.frame(formula, data)
  Y  <- model.response(mf); time <- Y[, "time"]; status <- Y[, "status"]
  tt <- delete.response(terms(mf))
  X  <- model.matrix(tt, mf)[, -1, drop = FALSE]

  grid <- sort(unique(time[status == 1]))
  if (length(grid) > max_times)
    grid <- unique(quantile(time[status == 1], seq(0, 1, length.out = max_times + 1)[-1], type = 1, names = FALSE))
  lt     <- log1p(grid)
  df     <- min(time_df, length(grid) - 1)
  knots  <- if (df > 1) quantile(lt, seq(0, 1, length.out = df + 1)[-c(1, df + 1)], names = FALSE) else numeric(0)
  bknots <- range(lt)

  st <- stack_rows(time, status, grid)
  Z  <- data.frame(X[st$.id, , drop = FALSE], time_basis(st$.tj, knots, bknots), check.names = TRUE)
  y  <- factor(ifelse(st$.y == 1, "event", "no_event"), levels = c("no_event", "event"))
  fit <- caretS3::caretS3(Z, y, method = method, ..., train_args = train_args)
  structure(list(fit = fit, terms = tt, xlev = .getXlevels(tt, mf), grid = grid,
                 knots = knots, bknots = bknots, cols = names(Z)), class = "survstack")
}

# Risk score = -RMST over [0, last grid time] (higher = worse prognosis)
predict.survstack <- function(object, newdata, ...) {
  X  <- model.matrix(object$terms, model.frame(object$terms, newdata, xlev = object$xlev))[, -1, drop = FALSE]
  n  <- nrow(X); K <- length(object$grid)
  Z  <- data.frame(X[rep(seq_len(n), K), , drop = FALSE],
                   time_basis(rep(object$grid, each = n), object$knots, object$bknots), check.names = TRUE)
  h  <- matrix(predict(object$fit, Z[, object$cols], type = "prob")[, "event"], n, K)
  S  <- t(apply(1 - h, 1, cumprod))
  -as.vector(cbind(1, S[, -K, drop = FALSE]) %*% diff(c(0, object$grid)))
}

cindex <- function(time, status, risk)
  unname(concordance(Surv(time, status) ~ risk, reverse = TRUE)$concordance)
```

## Data and learners

Five classic datasets (complete cases). All learners use caret's default hyperparameters via `caretS3`
(no resampling), except `glmnet`, which gets one fixed λ because caret's default grid can give `NA`
without resampling. `ranger` and `svmRadial` are left out: they only return probabilities with
`classProbs = TRUE`, which `caretS3` does not set.


```R
lung2 <- within(survival::lung, { status <- status - 1L; sex <- factor(sex) })
pbc2  <- within(survival::pbc[1:312, ], { status <- as.integer(status == 2); trt <- factor(trt) })
D <- list(
  lung    = list(f = Surv(time, status) ~ ., d = na.omit(lung2[, c("time","status","age","sex","ph.ecog","ph.karno","pat.karno","meal.cal","wt.loss")])),
  veteran = list(f = Surv(time, status) ~ ., d = survival::veteran),
  pbc     = list(f = Surv(time, status) ~ ., d = na.omit(pbc2[, c("time","status","trt","age","sex","ascites","hepato","spiders","edema",
                                                                 "bili","albumin","copper","alk.phos","ast","platelet","protime","stage")])),
  gbsg    = list(f = Surv(rfstime, status) ~ ., d = survival::gbsg[, c("rfstime","status","age","meno","size","grade","nodes","pgr","er","hormon")]),
  colon   = list(f = Surv(time, status) ~ ., d = na.omit(subset(survival::colon, etype == 2)[, c("time","status","rx","sex","age","obstruct",
                                                        "perfor","adhere","nodes","differ","extent","surg","node4")]))
)

sc <- list(preProcess = c("center", "scale"))
learners <- list(
  glm = list(), glmnet = list(alpha = 1, lambda = 1e-3, train_args = sc), lda = list(),
  gbm = list(train_args = list(verbose = FALSE)), rf = list(), treebag = list(),
  nnet = list(train_args = c(sc, list(trace = FALSE))), knn = list(train_args = sc),
  LogitBoost = list(), rpart = list(), earth = list()
)
```

## The loop

For each dataset, `n_rep` stratified 70/30 splits (one seed per split). Cox and every stacked learner
are scored on the same test set.


```R
n_rep <- 5
res <- list()
t0 <- Sys.time()
for (k in seq_along(D)) {
  dn <- names(D)[k]; f <- D[[dn]]$f; d <- D[[dn]]$d
  status <- model.response(model.frame(f, d))[, "status"]
  for (r in seq_len(n_rep)) {
    set.seed(1000 * k + r)
    i  <- unlist(lapply(split(seq_along(status), status), function(s) s[sample.int(length(s), floor(0.7 * length(s)))]))
    tr <- d[i, ]; te <- d[-i, ]
    yt <- model.response(model.frame(f, te))
    score <- function(risk) cindex(yt[, "time"], yt[, "status"], risk)
    res[[length(res) + 1]] <- data.frame(data = dn, rep = r, model = "CoxPH",
                                         C = score(predict(coxph(f, tr), te, type = "lp")))
    for (nm in names(learners)) {
      C <- tryCatch(score(predict(suppressWarnings(do.call(survstack, c(list(f, tr, method = nm), learners[[nm]]))), te)),
                    error = function(e) { message(dn, "/", nm, ": ", conditionMessage(e)); NA })
      res[[length(res) + 1]] <- data.frame(data = dn, rep = r, model = nm, C = C)
    }
  }
  cat(sprintf("%-8s done (%.0f s)\n", dn, as.numeric(difftime(Sys.time(), t0, units = "secs"))))
}
res <- do.call(rbind, res)
res$C_cox <- res$C[res$model == "CoxPH"][match(paste(res$data, res$rep),
                                               paste(res$data, res$rep)[res$model == "CoxPH"])]
res$dC <- res$C - res$C_cox
```

    Loading required package: earth
    
    Loading required package: Formula
    
    Loading required package: plotmo
    
    Loading required package: plotrix
    
    Loading required package: TeachingDemos
    


    lung     done (12 s)
    veteran  done (20 s)
    pbc      done (46 s)
    gbsg     done (99 s)
    colon    done (206 s)


## Table: test-set C-index vs Cox

Mean C-index per learner and dataset (Cox in the first row), then the mean paired difference from Cox
and the number of splits (out of all datasets × `n_rep`) on which the learner beat Cox.


```R
models <- c("CoxPH", names(learners))
dsets  <- names(D)
meanC  <- tapply(res$C, list(res$model, res$data), mean)[models, dsets]
print(round(cbind(meanC, average = rowMeans(meanC)), 3))

dC   <- tapply(res$dC, list(res$model, res$data), mean)[names(learners), dsets]
wins <- tapply(res$dC > 0, res$model, sum, na.rm = TRUE)[names(learners)]
vs   <- data.frame(round(dC, 3), average = round(rowMeans(dC), 3),
                   beats_cox = sprintf("%d / %d", wins, n_rep * length(dsets)))
cat("\nMean difference from Cox (learner C minus Cox C, same splits; positive = better than Cox)\n")
print(vs[order(-vs$average), ])
```

                lung veteran   pbc  gbsg colon average
    CoxPH      0.602   0.729 0.817 0.683 0.658   0.698
    glm        0.603   0.726 0.818 0.683 0.659   0.698
    glmnet     0.605   0.729 0.820 0.681 0.658   0.698
    lda        0.600   0.728 0.811 0.686 0.661   0.697
    gbm        0.578   0.728 0.791 0.694 0.652   0.689
    rf         0.571   0.711 0.796 0.659 0.657   0.679
    treebag    0.537   0.702 0.758 0.622 0.631   0.650
    nnet       0.593   0.695 0.787 0.677 0.648   0.680
    knn        0.607   0.598 0.726 0.575 0.586   0.618
    LogitBoost 0.548   0.611 0.755 0.612 0.562   0.618
    rpart      0.500   0.500 0.500 0.500 0.500   0.500
    earth      0.500   0.500 0.748 0.500 0.544   0.558
    
    Mean difference from Cox (learner C minus Cox C, same splits; positive = better than Cox)
                 lung veteran    pbc   gbsg  colon average beats_cox
    glmnet      0.003   0.000  0.003 -0.002  0.000   0.001   14 / 25
    glm         0.002  -0.003  0.001  0.001  0.000   0.000   15 / 25
    lda        -0.002  -0.001 -0.006  0.003  0.003  -0.001   10 / 25
    gbm        -0.024  -0.001 -0.025  0.011 -0.006  -0.009    7 / 25
    nnet       -0.009  -0.034 -0.030 -0.006 -0.010  -0.018    8 / 25
    rf         -0.031  -0.018 -0.020 -0.024 -0.001  -0.019    7 / 25
    treebag    -0.065  -0.027 -0.058 -0.061 -0.028  -0.048    3 / 25
    knn         0.005  -0.131 -0.091 -0.108 -0.072  -0.080    3 / 25
    LogitBoost -0.054  -0.118 -0.061 -0.071 -0.096  -0.080    0 / 25
    earth      -0.102  -0.229 -0.068 -0.183 -0.115  -0.139    0 / 25
    rpart      -0.102  -0.229 -0.317 -0.183 -0.158  -0.198    0 / 25


## Graphs


```R
# 1) Mean paired difference from Cox per learner, one dot per dataset; 0 = Cox
ds_col <- setNames(c("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"), dsets)
dmean  <- tapply(res$dC, list(res$model, res$data), mean)[rev(names(learners)), dsets]
op <- par(mar = c(4.5, 7, 1, 1), las = 1)
plot(NA, xlim = range(dmean, na.rm = TRUE) + c(-0.01, 0.01), ylim = c(0.5, nrow(dmean) + 1.4),
     yaxt = "n", xlab = "Test-set C-index minus Cox C-index (mean over splits)", ylab = "", bty = "l")
abline(v = 0, col = "grey40", lwd = 2)
abline(h = seq_len(nrow(dmean)), col = "grey92")
axis(2, at = seq_len(nrow(dmean)), labels = rownames(dmean), tick = FALSE)
for (dn in dsets) points(dmean[, dn], seq_len(nrow(dmean)), pch = 21, bg = ds_col[dn], col = "white", cex = 1.6)
legend("topleft", legend = dsets, pt.bg = ds_col, pch = 21, col = "white", pt.cex = 1.5, bty = "n", ncol = 5)
text(0, nrow(dmean) + 0.6, "Cox", pos = 4, col = "grey30", cex = 0.85)
par(op)
```


    
![image-title-here]({{base}}/images/2026-12-13/2026-12-13-survival-stacking-caretS3-vs-cox_11_0.png){:class="img-responsive"}
    



```R
# 2) Every split: learner C-index (y) against Cox C-index (x); above the diagonal = better than Cox
op <- par(mfrow = c(3, 4), mar = c(3.5, 3.5, 2, 0.5), mgp = c(2.2, 0.6, 0), las = 1)
lims <- range(res$C, na.rm = TRUE)
for (nm in names(learners)) {
  g <- res[res$model == nm, ]
  plot(g$C_cox, g$C, xlim = lims, ylim = lims, pch = 21, bg = ds_col[g$data], col = "white", cex = 1.3,
       xlab = "Cox C-index", ylab = paste(nm, "C-index"), main = nm, bty = "l")
  abline(0, 1, col = "grey40", lwd = 1.5)
}
plot.new()
legend("center", legend = dsets, pt.bg = ds_col, pch = 21, col = "white", pt.cex = 1.6, bty = "n",
       title = "dataset")
par(op)
```


    
![image-title-here]({{base}}/images/2026-12-13/2026-12-13-survival-stacking-caretS3-vs-cox_12_0.png){:class="img-responsive"}
    

