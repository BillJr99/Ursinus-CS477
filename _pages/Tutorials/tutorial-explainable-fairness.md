---
layout: textbook
permalink: /Tutorials/ExplainableFairness
title: 'CS477: Exact and Sampled Shapley Values, Demographic Parity, and a Stability Check'

info:
  coursenum: CS477
  purpose: "To compute an exact three-feature Shapley vector by hand, sample it, measure demographic parity, run a stability check, and outline a model card."
  eyebrow: "Tutorial"
  numbering: false
tags:
- explainability
- shapley
- fairness
- responsible-ai
---

## Overview

This is the worked companion to the *Explainable and Responsible AI* deck. We use one tiny prediction function so every number can be checked with paper and a calculator:

$$
f(x_1, x_2, x_3) = 2x_1 - x_2 + 0.5x_3 + 0.5x_1x_2,
$$

with each feature either present ($$1$$) or absent ($$0$$). The interaction term $$0.5x_1x_2$$ adds output only when features 1 and 2 are both present, so the credit for it has to be shared between them.

## 1. Exact Shapley for Three Features

The Shapley value of a feature is its average marginal contribution over all orders in which the features could join, starting from the empty set. For three features there are $$3! = 6$$ orders. Write the marginal contribution in join order.

| Order | Marginal contributions in join order |
|---|---|
| (1, 2, 3) | [2.0, -0.5, 0.5] |
| (1, 3, 2) | [2.0, 0.5, -0.5] |
| (2, 1, 3) | [-1.0, 2.5, 0.5] |
| (2, 3, 1) | [-1.0, 0.5, 2.5] |
| (3, 1, 2) | [0.5, 2.0, -0.5] |
| (3, 2, 1) | [0.5, -1.0, 2.5] |

Read the first row: with nothing present, $$f=0$$. Feature 1 arrives and $$f$$ becomes $$2$$, so its marginal is $$2$$. Then feature 2 arrives; $$f$$ goes from $$2$$ to $$2 - 1 + 0.5 = 1.5$$, so its marginal is $$-0.5$$. Then feature 3 arrives; $$f$$ goes from $$1.5$$ to $$2$$, so its marginal is $$0.5$$.

Averaging each **feature** across the six orders gives:

$$\phi = [2.25,\ -0.75,\ 0.5].$$

The sum is $$2.25 - 0.75 + 0.5 = 2.0$$, which equals $$f(1,1,1) - f(0,0,0) = 2 - 0$$. That is the **efficiency axiom**: the attributions add up to the whole change in output.

### The same in code

```python
import itertools
import numpy as np

w = np.array([2.0, -1.0, 0.5])
def f(x):
    x = np.asarray(x, dtype=float)
    return float(w @ x + 0.5 * x[0] * x[1])

perms = list(itertools.permutations([0, 1, 2]))
phi_sum = np.zeros(3)
for pi in perms:
    x = np.zeros(3)
    prev = f(x)
    marginals = []
    for j in pi:
        x[j] = 1.0
        val = f(x)
        marginals.append(val - prev)
        prev = val
    print("order", pi, "marginals in join order:", np.round(marginals, 6))
    for k, j in enumerate(pi):
        phi_sum[j] += marginals[k]
phi_exact = phi_sum / len(perms)
print("phi exact:", np.round(phi_exact, 6))
print("sum:", round(float(phi_exact.sum()), 6),
      "output shift:", round(f(np.ones(3)) - f(np.zeros(3)), 6))
```

```text
order (0, 1, 2) marginals in join order: [ 2.  -0.5  0.5]
order (0, 2, 1) marginals in join order: [ 2.   0.5 -0.5]
order (1, 0, 2) marginals in join order: [-1.   2.5  0.5]
order (1, 2, 0) marginals in join order: [-1.   0.5  2.5]
order (2, 0, 1) marginals in join order: [ 0.5  2.  -0.5]
order (2, 1, 0) marginals in join order: [ 0.5 -1.   2.5]
phi exact: [ 2.25 -0.75  0.5 ]
sum: 2.0 output shift: 2.0
```

Note that the third column is not the attribution of feature 3. Each row lists the marginal of whichever feature joins at that position, so the code credits `pi[k]` with `marginals[k]`.

**Exercise.** Change the interaction coefficient from $$0.5$$ to $$1.0$$ and recompute by hand for the order (2, 1, 3). What are the three marginal contributions?

<details markdown="1">
<summary>Answer</summary>

With $$f(x) = 2x_1 - x_2 + 0.5x_3 + x_1x_2$$: feature 2 arrives first, so $$f = -1$$ and its marginal is $$-1$$. Feature 1 arrives next, so $$f = 2 - 1 + 1 = 2$$ and its marginal is $$3$$. Feature 3 arrives last, so $$f = 2.5$$ and its marginal is $$0.5$$. The row is $$[-1, 3, 0.5]$$ in join order.
</details>

## 2. Sampled Shapley

Exact enumeration costs $$2^d$$ evaluations. For three features that is fine; for thirty it is over a billion. The sampling shortcut draws random orders and averages the marginal contributions.

```python
def mc_shapley(f, d, M, seed):
    rng = np.random.default_rng(seed)
    phi = np.zeros(d)
    for _ in range(M):
        pi = rng.permutation(d)
        x = np.zeros(d)
        prev = f(x)
        for j in pi:
            x[j] = 1.0
            val = f(x)
            phi[j] += val - prev
            prev = val
    return phi / M

for M in (1, 3, 7, 20, 100, 1000):
    p = mc_shapley(f, 3, M, 1)
    print(f"M={M}: phi={np.round(p, 6)} sum={round(float(p.sum()), 6)}")
```

```text
M=1: phi=[ 2.  -0.5  0.5] sum=2.0
M=3: phi=[ 2.166667 -0.666667  0.5     ] sum=2.0
M=7: phi=[ 2.285714 -0.785714  0.5     ] sum=2.0
M=20: phi=[ 2.275 -0.775  0.5  ] sum=2.0
M=100: phi=[ 2.255 -0.755  0.5  ] sum=2.0
M=1000: phi=[ 2.2635 -0.7635  0.5   ] sum=2.0
```

Two things to notice. The sum stays exactly $$2.0$$ even when individual values are wrong, because every permutation ends at $$f(1,1,1)$$ and starts at $$f(0,0,0)$$, so efficiency holds by construction. And the values settle toward the exact $$[2.25, -0.75, 0.5]$$ as $$M$$ grows; a few thousand permutations are usually enough for a smooth estimate.

## 3. Demographic Parity

Group fairness asks whether a model's positive rate differs across groups. Suppose the model approves 80 of 120 people in group 0 and 45 of 100 in group 1.

```python
groups = {"group 0": (80, 120), "group 1": (45, 100)}
rates = {g: a / n for g, (a, n) in groups.items()}
dp = abs(rates["group 0"] - rates["group 1"])
print("positive rates:", {g: round(r, 6) for g, r in rates.items()})
print("demographic parity gap:", round(dp, 6))
```

```text
positive rates: {'group 0': 0.666667, 'group 1': 0.45}
demographic parity gap: 0.216667
```

The gap is about 21.7 percentage points. A threshold on this gap is a policy choice, not a mathematical fact: different applications tolerate different gaps, and no single metric captures every notion of fairness.

**Exercise.** Add a third group with 30 approvals out of 40. What is the largest pairwise demographic-parity gap now?

<details markdown="1">
<summary>Answer</summary>

Group 2 has rate $$30/40 = 0.75$$. The pairwise gaps are $$|0.75 - 0.666667| = 0.083333$$, $$|0.75 - 0.45| = 0.30$$ and $$|0.666667 - 0.45| = 0.216667$$. The largest is $$0.30$$ between group 2 and group 1.
</details>

## 4. A Stability Check

An explanation should not swing wildly when the input barely changes. One simple test: recompute the Shapley vector for small Gaussian perturbations of the baseline and record the largest change.

```python
def phi_exact_of_x(x0):
    phi = np.zeros(3)
    for pi in perms:
        x = x0.copy()
        prev = f(x)
        for j in pi:
            x[j] = 1.0
            val = f(x)
            phi[j] += val - prev
            prev = val
    return phi / len(perms)

base = phi_exact_of_x(np.zeros(3))
worst = 0.0
for seed in range(5):
    rng = np.random.default_rng(seed)
    x0 = np.zeros(3) + rng.normal(0, 0.01, size=3)
    diff = np.max(np.abs(phi_exact_of_x(x0) - base))
    worst = max(worst, diff)
    print(f"seed {seed}: max |delta phi| = {diff:.6f}")
print("worst:", round(worst, 6))
```

```text
seed 0: max |delta phi| = 0.003202
seed 1: max |delta phi| = 0.007019
seed 2: max |delta phi| = 0.005558
seed 3: max |delta phi| = 0.052179
seed 4: max |delta phi| = 0.014226
worst: 0.052179
```

The worst single attribution moves by about $$0.05$$ on an output scale of $$2$$. It comes from seed 3, whose noise is the largest: feature 1 starts at about $$0.02$$ instead of $$0$$. Its attribution is about $$2.25$$ times the distance from its starting value to $$1$$, so it shrinks by about $$0.05$$. The explanation moves in proportion to the input, so this function passes the check. A change much larger than the noise could explain would be a warning.

**Exercise.** Run the loop with `rng.normal(0, 0.001, size=3)` instead of `0.01`. Roughly how much smaller is the worst change?

<details markdown="1">
<summary>Answer</summary>

About ten times smaller: $$0.00523$$ instead of $$0.052179$$. The same seeds draw the same noise, scaled by a tenth, and this $$f$$ is close to linear near the baseline.
</details>

## 5. Model Card Outline

A model card is a short document that travels with the model. For a credit model, include:

- **Intended use and users.** Who decides with it, and what decisions are out of scope.
- **Training data.** Source, time span, and known gaps or under-represented groups.
- **Performance.** Overall metrics plus per-group slices, including the demographic parity gap you computed above.
- **Explanation method.** Which attribution method, what baseline, and its stability result.
- **Fairness and thresholds.** Which metric is constrained, at what threshold, and who approved it.
- **Limitations and failure modes.** Cases the model handles poorly, and what human review catches them.
- **Monitoring.** What is logged, what triggers a review, and how often the card is refreshed.
- **Version and ownership.** Who owns the model, who can change it, and where the audit trail lives.

A card does not make a model fair. It makes the claims about the model checkable, which is what lets someone else disagree with you in writing.

## Try One More Thing

Take the sampled Shapley from Section 2 and rerun it with `seed=2` and `M=1000`. Compare the largest absolute difference from the exact vector with the seed-1 result, and say which feature is hardest to pin down.

<details markdown="1">
<summary>Answer</summary>

Both seeds land close to $$[2.25, -0.75, 0.5]$$: the largest error is $$0.0135$$ for seed 1 and $$0.0115$$ for seed 2. Features 1 and 2 are equally hard. Whichever of them joins second receives the interaction's $$0.5$$, so their errors have the same size and opposite signs. Feature 3 has no error at all, because its contribution is $$0.5$$ in every order.
</details>
