---
layout: textbook
permalink: /Tutorials/BayesEstimators
title: "CS477: Bayes Estimators, Likelihood Ratios and the Kalman Filter"

info:
  coursenum: CS477
  eyebrow: "Tutorial"
  numbering: false

tags:
  - probability
  - bayesian
  - kalman
---

The Bayes filter says how a belief moves. Three tools sit on top of it: the estimator you act on, the way evidence combines, and the closed form when the model is linear and Gaussian. This page works each one by hand, then in code, then asks you to change something small.

## Loss, Risk and Bayes Estimators

The **Bayes action** minimizes posterior risk, and the right estimator depends on the loss. The derivation follows from minimizing the posterior expected loss.

| Loss | Bayes estimator |
|---|---|
| Squared error $$(\theta-a)^2$$ | Posterior mean |
| Absolute error | Posterior median |
| 0-1 loss | MAP |

**By hand.** A belief puts $$0.25$$ on $$\theta = 0$$, $$0.5$$ on $$\theta = 1$$ and $$0.25$$ on $$\theta = 2$$. The posterior mean is $$0.25(0) + 0.5(1) + 0.25(2) = 1$$. The median is also $$1$$, and the MAP is $$1$$. Now move the mass so the belief is $$0.4$$ on $$0$$ and $$0.6$$ on $$2$$: the mean is $$1.2$$, the median is $$2$$, and the MAP is $$2$$. The mean falls at a value the belief gives no probability to; the median and MAP sit on the more likely one.

**In code.**

```python
import numpy as np

values = np.array([0.0, 1.0, 2.0])
belief = np.array([0.25, 0.5, 0.25])
print("mean:", belief @ values)
print("MAP:", values[belief.argmax()])
```

Output:

```text
mean: 1.0
MAP: 1.0
```

**Try a small change.** Give the belief two well-separated peaks and compute the mean, median and MAP. The mean lands between the peaks, where the belief is small. It still has the smallest expected squared error, because it is never far from either peak. If only an exact hit counts, the 0-1 loss applies and the MAP is the better choice.

## Likelihood Ratios and Log-Odds

The likelihood ratio updates odds by multiplication, and logs turn the product into a sum.

**By hand.** Start with a prior probability of $$0.1$$, so the prior odds are $$0.1/0.9 = 1/9$$. Three independent pieces of evidence have likelihood ratios $$3$$, $$0.5$$ and $$2$$. The posterior odds are $$(1/9) \times 3 \times 0.5 \times 2 = 1/3$$, so the posterior probability is $$(1/3)/(1 + 1/3) = 0.25$$. The belief went up from $$0.1$$ to $$0.25$$.

**In code.**

```python
import math

def update_log_odds(lg_prior, log_lr):
    return lg_prior + log_lr

pi = 0.1
lg_prior = math.log(pi / (1 - pi))
log_lrs = [math.log(3), math.log(0.5), math.log(2)]
lg_post = lg_prior
for r in log_lrs:
    lg_post = update_log_odds(lg_post, r)
post = math.exp(lg_post) / (1 + math.exp(lg_post))
print("Posterior probability:", round(post, 4))
```

Output:

```text
Posterior probability: 0.25
```

**Try a small change.** Change `pi` to `0.5` and rerun. The log-odds shift by the same amount, $$\log 3$$, but the probability moves more: from $$0.5$$ to $$0.75$$, against $$0.1$$ to $$0.25$$. The logistic curve is steepest at $$0.5$$ and flattens near 0 and 1.

## Kalman Filtering

When dynamics and observations are linear and the noise is Gaussian, the Bayes filter has a closed form. The predict step moves the mean and grows the variance; the update step pulls the mean toward the measurement by the Kalman gain.

**By hand.** Start with prior mean $$0$$ and variance $$1$$. One measurement $$z = 1$$ arrives with measurement variance $$R = 0.25$$ and process variance $$Q = 0.01$$. Predict: mean $$0$$, variance $$1 + 0.01 = 1.01$$. Update: $$S = 1.01 + 0.25 = 1.26$$, $$K = 1.01/1.26 = 0.802$$, mean $$0 + 0.802(1 - 0) = 0.802$$, variance $$(1 - 0.802)(1.01) = 0.200$$. The measurement moved the mean most of the way.

**In code.**

```python
import numpy as np

A, H = 1.0, 1.0
Q, R = 0.01, 0.25
xhat, P = 0.0, 1.0
u = 0.0

zs = [1.2, 0.9, 1.1, 1.0, 0.95]
for z in zs:
    xhat = A * xhat + 0 * u
    P = A * P * A + Q
    S = H * P * H + R
    K = P * H / S
    xhat = xhat + K * (z - H * xhat)
    P = (1 - K * H) * P
    print(f"z={z:.2f}  xhat={xhat:.3f}  P={P:.3f}")
```

Output:

```text
z=1.20  xhat=0.962  P=0.200
z=0.90  xhat=0.934  P=0.114
z=1.10  xhat=0.989  P=0.083
z=1.00  xhat=0.992  P=0.068
z=0.95  xhat=0.982  P=0.059
```

**Try a small change.** Change `R` to `4.0` and `0.01` and compare how fast `xhat` follows the measurements. Larger $$R$$ means less trust in the measurement, so the gain is smaller and the estimate moves slowly.

**You've succeeded when** you can say which estimator matches which loss, why the log-odds add, and what the Kalman gain does when the measurement noise grows.
