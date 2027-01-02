---
layout: textbook
permalink: /Tutorials/BayesianUpdates
title: "CS477: Bayesian Updates with the Beta and Gaussian"

info:
  coursenum: CS477
  eyebrow: "Tutorial"
  numbering: false
  objectives:
    - "Updated a Beta prior on a coin by hand and read the posterior mean and MAP"
    - "Updated a Gaussian mean with known variance by hand as a precision-weighted average"
    - "Checked both updates against the conjugate formulas in code"
    - "Used a posterior predictive check to compare a model with its own predictions"

tags:
  - bayesian
  - probabilistic-models
  - assignment-companion
---

## Learning Goals

By the end of this page you can update a Beta prior and a Gaussian mean by hand, and check the arithmetic with
code. The longer derivations, the Naive Bayes variants and the Kalman filter are in the
[Bayesian Inference practice deck]({{ site.lia_viewer_url }}{{ site.raw_pages_url }}Activities/liascript-bayesianinference-practice.md).

## Beta-Binomial by hand

A coin has unknown bias $$\theta$$. Start with a $$\mathrm{Beta}(2, 2)$$ prior. You see 12 heads in 20 flips. The
posterior is conjugate:

$$\theta \mid k, n \sim \mathrm{Beta}(\alpha + k,\ \beta + n - k) = \mathrm{Beta}(2 + 12,\ 2 + 8) = \mathrm{Beta}(14, 10).$$

The posterior mean is

$$\mathbb{E}[\theta \mid k, n] = \frac{\alpha + k}{\alpha + \beta + n} = \frac{14}{24} \approx 0.583.$$

The MAP value, for $$\alpha, \beta > 1$$, is

$$\theta_{\mathrm{MAP}} = \frac{\alpha + k - 1}{\alpha + \beta + n - 2} = \frac{13}{22} \approx 0.591.$$

The chance the next flip is a head equals the posterior mean, $$0.583$$.

## Gaussian mean with known variance by hand

Now $$X_i \sim \mathcal{N}(\mu, \sigma^2)$$ with $$\sigma^2 = 4$$ known, and a prior
$$\mu \sim \mathcal{N}(\mu_0, \tau_0^2)$$ with $$\mu_0 = 0$$, $$\tau_0^2 = 1$$. Take $$n = 4$$ observations with
sample mean $$\bar x = 2$$. The posterior mean is a precision-weighted average:

$$\mu_{\text{post}} = \frac{\mu_0/\tau_0^2 + n\bar x/\sigma^2}{1/\tau_0^2 + n/\sigma^2}
= \frac{0/1 + 4 \cdot 2/4}{1/1 + 4/4} = \frac{2}{2} = 1,$$

and the posterior variance is

$$\tau_{\text{post}}^2 = \frac{1}{1/\tau_0^2 + n/\sigma^2} = \frac{1}{1 + 1} = 0.5.$$

The data precision $$n/\sigma^2 = 1$$ equals the prior precision $$1$$, so the posterior mean sits halfway between
$$0$$ and $$2$$. As $$n$$ grows, the data precision grows and the posterior mean moves toward $$\bar x$$.

## The same updates in code

```python
import numpy as np
from scipy import stats

# Beta-Binomial
alpha, beta, k, n = 2.0, 2.0, 12, 20
a_post, b_post = alpha + k, beta + (n - k)
print("Beta posterior:", (a_post, b_post))
print("posterior mean:", a_post / (a_post + b_post))
print("MAP:", (a_post - 1) / (a_post + b_post - 2))

# Gaussian mean with known variance
mu0, tau0_sq, sigma_sq = 0.0, 1.0, 4.0
x = np.array([1.5, 2.5, 2.0, 2.0])          # n = 4, xbar = 2
prec0, prec = 1.0 / tau0_sq, 1.0 / sigma_sq
post_var = 1.0 / (prec0 + len(x) * prec)
post_mean = post_var * (prec0 * mu0 + len(x) * prec * x.mean())
print("Gaussian posterior mean, var:", round(post_mean, 3), round(post_var, 3))

# Posterior predictive for a new draw: N(post_mean, sigma_sq + post_var)
print("predictive sd:", round(float(np.sqrt(sigma_sq + post_var)), 3))
```

Output:

```
Beta posterior: (14.0, 10.0)
posterior mean: 0.5833333333333334
MAP: 0.5909090909090909
Gaussian posterior mean, var: 1.0 0.5
predictive sd: 2.121
```

## A posterior predictive check

A model should be able to reproduce the data it was fit on. Draw replicated datasets from the posterior
predictive, compute a summary statistic for each, and compare with the observed statistic:

```python
rng = np.random.default_rng(0)
reps = 500
sims = []
for _ in range(reps):
    mu_sim = rng.normal(post_mean, np.sqrt(post_var))
    x_new = rng.normal(mu_sim, np.sqrt(sigma_sq), size=len(x))
    sims.append(x_new.mean())
sims = np.array(sims)
observed = x.mean()
print("observed mean:", round(observed, 3))
print("fraction of replicates at or below the observed mean:", round(float((sims <= observed).mean()), 3))
```

Output:

```
observed mean: 2.0
fraction of replicates at or below the observed mean: 0.818
```

A fraction near 0 or 1 means the observed value sits in the tail of the model's own predictions, which is evidence
the model is a poor fit. The full workflow is in the
[practice deck]({{ site.lia_viewer_url }}{{ site.raw_pages_url }}Activities/liascript-bayesianinference-practice.md).

## You've succeeded when

- You can compute the Beta posterior mean and MAP for 12 heads in 20 flips without the code.
- You can compute the Gaussian posterior mean and variance for the numbers above.
- You can say what a posterior predictive check compares.

## Try this

- Change the prior to $$\mathrm{Beta}(1, 1)$$ and recompute the posterior mean. How far does it move?
- Double the sample size in the Gaussian problem (keep $$\bar x = 2$$) and recompute the posterior mean and
  variance. Which precision now dominates?

## Links

- [Bayesian Inference practice deck]({{ site.lia_viewer_url }}{{ site.raw_pages_url }}Activities/liascript-bayesianinference-practice.md): the
  full derivations, Naive Bayes variants, Kalman filtering and the chase game.
- [Bayesian Inference class deck]({{ site.lia_viewer_url }}{{ site.raw_pages_url }}Activities/liascript-bayesianinference.md).
- [Assignment: Bayesian Inference and Naive Bayes]({{ site.baseurl }}/Assignments/BayesianInference): Stage 1 is
  the Beta update, Stage 2 the Gaussian update, Stage 3 the predictive check.
