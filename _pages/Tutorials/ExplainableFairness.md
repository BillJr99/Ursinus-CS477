---
layout: textbook
permalink: /Tutorials/ExplainableFairness
title: "CS477: Shapley Values and One Fairness Metric"

info:
  coursenum: CS477
  eyebrow: "Tutorial"
  numbering: false
  objectives:
    - "Compute all three Shapley values for a toy three-feature game by hand"
    - "Reproduce them with a Monte Carlo implementation and check efficiency"
    - "Compute a demographic-parity difference from two group counts"

tags:
  - explainable-ai
  - fairness
---


## Learning Goals

This tutorial supports the [explainable AI class deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-explainable.md) and the [final project](https://www.billmongan.com/Ursinus-CS477/Projects/Project). Work through it after class. By the end you can compute one Shapley value by hand, check it in code, and compute one group-fairness metric.

## Three Features, By Hand

A prediction depends on three features. Its coalition values are:

| S | empty set | feature 1 | feature 2 | feature 3 | features 1 and 2 | features 1 and 3 | features 2 and 3 | all three |
|---|---|---|---|---|---|---|---|---|
| v(S) | 0 | 1 | 2 | 0 | 4 | 2 | 3 | 6 |

The Shapley weight for a subset of size $$\lvert S\rvert$$ is $$\frac{\lvert S\rvert!\,(d-\lvert S\rvert-1)!}{d!}$$, so with $$d=3$$ the weights are $$1/3$$ for $$\lvert S\rvert=0$$, $$1/6$$ for $$\lvert S\rvert=1$$, and $$1/3$$ for $$\lvert S\rvert=2$$.

For feature 1:

$$
\phi_1 = \tfrac13(1-0)+\tfrac16(4-2)+\tfrac16(2-0)+\tfrac13(6-3)
= \tfrac13+\tfrac13+\tfrac13+1 = 2.
$$

For feature 2:

$$
\phi_2 = \tfrac13(2-0)+\tfrac16(4-1)+\tfrac16(3-0)+\tfrac13(6-2) = 3.
$$

For feature 3:

$$
\phi_3 = \tfrac13(0-0)+\tfrac16(2-1)+\tfrac16(3-2)+\tfrac13(6-4) = 1.
$$

The values add to $$6-0$$, which is efficiency.

<details markdown="1">
<summary>Check</summary>

- Feature 3 is a dummy here in some coalitions but not all, so its value is not zero.
- Swapping features 1 and 2 would change the totals; symmetry only applies to interchangeable players.

</details>

## The Same Idea in Code

The toy model is $$f(x)=\operatorname{ReLU}(0.5x_1+0.3x_2-0.2x_3)$$, evaluated at $$x=(1,2,0)$$ against a zero baseline.

```python
import numpy as np, itertools, math

w = np.array([0.5, 0.3, -0.2])
x = np.array([1., 2., 0.])
base = np.zeros(3)
f = lambda z: max(0.0, float(w @ z))
d = 3

phi = np.zeros(d)
for i in range(d):
    rest = [j for j in range(d) if j != i]
    for r in range(d):
        for S in itertools.combinations(rest, r):
            coef = math.factorial(r) * math.factorial(d - r - 1) / math.factorial(d)
            v = lambda T: f(np.array([x[j] if j in T else 0.0 for j in range(d)]))
            phi[i] += coef * (v(set(S) | {i}) - v(set(S)))
print("exact:", np.round(phi, 4), "sum:", round(phi.sum(), 4),
      "shift:", round(f(x) - f(base), 4))

rng = np.random.default_rng(0)
M = 2000
mc = np.zeros(d)
for _ in range(M):
    pi = rng.permutation(d)
    cur = base.copy(); prev = f(cur)
    for j in pi:
        nxt = cur.copy(); nxt[j] = x[j]
        val = f(nxt); mc[j] += val - prev; cur, prev = nxt, val
mc /= M
print("monte carlo:", np.round(mc, 4), "sum:", round(mc.sum(), 4))
```

Run it once. You should see something like:

```text
exact: [0.5 0.6 0. ] sum: 1.1 shift: 1.1
monte carlo: [0.5 0.6 0. ] sum: 1.1
```

## A Fairness Metric, By Hand

Group 0 has 70 approvals out of 100 people; group 1 has 45 out of 100. The demographic-parity difference is:

$$
\mathrm{DP}=\bigl|\tfrac{70}{100}-\tfrac{45}{100}\bigr|=0.25.
$$

A 25 percentage-point gap. That number alone does not say why the gap exists or which decision is fair; it says where to look next.

## Try a Small Change

Add a fourth feature with value function entries of your own, recompute one Shapley value by hand, and check it against the code.

<details markdown="1">
<summary>What to look for</summary>

The exact sum still equals $$v(N)-v(\emptyset)$$. With more features the number of subsets doubles each time, which is why the sampling version matters in practice.

</details>

## Where This Goes

The [final project](https://www.billmongan.com/Ursinus-CS477/Projects/Project) asks for at least one explainability method and an ethical reflection. This page's exact-then-sampled pattern is a compact way to show that your explainer agrees with a definition before you quote any number from it.
