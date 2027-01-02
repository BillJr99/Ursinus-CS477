---
layout: textbook
permalink: /Tutorials/DataAndFeatures
title: "CS477: Data and Features, a Small Worked Workflow"

info:
  coursenum: CS477
  eyebrow: "Tutorial"
  numbering: false
  objectives:
    - "Described a dataset as a matrix of examples and features with a label vector"
    - "Computed a weighted-sum score and a threshold decision by hand"
    - "Split data before fitting and explained leakage"
    - "Fit a weighted sum with least squares and evaluated it on an untouched test split"

tags:
  - data
  - machine-learning
  - assignment-companion
---

## Learning Goals

By the end of this page you can describe a dataset as a matrix, score an example with a weighted sum, split before
fitting, and fit and evaluate a small model in code. The class deck argues why the split is the only honest score;
this page works the workflow.

## The data matrix

A dataset is a table $$X \in \mathbb{R}^{n \times d}$$: $$n$$ examples (rows) and $$d$$ features (columns). A
supervised dataset adds a label vector $$y$$.

| # | income (\$k) | late payments | score $$y$$ |
|---|---|---|---|
| 1 | 60 | 2 | 65 |
| 2 | 20 | 1 | 15 |
| 3 | 80 | 0 | 165 |
| 4 | 35 | 3 | -15 |

A **feature** is a property you choose to show the learner. Choosing features is modeling: it carries your
knowledge of the problem and your judgment about fairness.

## A weighted sum and a threshold

A linear score is

$$\text{score} = w_1 x_1 + w_2 x_2 + b.$$

Take $$w_1 = 2$$ (income helps), $$w_2 = -30$$ (lateness hurts), $$b = 5$$. For example 1:

$$\text{score} = 2(60) - 30(2) + 5 = 120 - 60 + 5 = 65.$$

Approve when the score is above 40. Example 1 (65) is approved; example 2 scores $$2(20) - 30(1) + 5 = 15$$ and is
denied. A threshold turns a number into a decision.

## Split before fitting

Fit the model on the **training** split only, then evaluate once on the untouched **test** split. That number is
the honest estimate of how the model will do on new data. Never tune on the test set; if you need to tune, hold
out a validation set or cross-validate.

**Leakage** is a feature that holds information you would not have at prediction time. A feature called "loan was
repaid" in a model that predicts loan repayment gives a very high training score and fails in use, because
nobody knows its value when the loan is requested.

## The workflow in code

```python
import numpy as np

rng = np.random.default_rng(477)
n = 200
X = np.column_stack([rng.uniform(0, 10, n), rng.integers(1, 5, n)])
y = 3 * X[:, 0] + 20 * X[:, 1] + rng.normal(0, 4, n)

# 1. Split before fitting (80/20)
idx = rng.permutation(n)
train, test = idx[:160], idx[160:]

# 2. Fit a weighted sum with least squares, adding a bias column
Xb = np.column_stack([X, np.ones(n)])
w, *_ = np.linalg.lstsq(Xb[train], y[train], rcond=None)
print("learned weights:", np.round(w, 2), " (true: [3, 20, 0])")

# 3. Evaluate on the untouched test split
pred = Xb[test] @ w
rmse = np.sqrt(np.mean((pred - y[test]) ** 2))
print("test RMSE:", round(rmse, 2), " (noise floor was 4)")
```

Output:

```
learned weights: [ 3.02 19.86  0.07]  (true: [3, 20, 0])
test RMSE: 4.02  (noise floor was 4)
```

The learned weights land near the true $$[3, 20, 0]$$ and the test RMSE near the noise floor, which is the
signature of a model that learned the pattern rather than memorizing the training rows.

## You've succeeded when

- You can compute the score for a new applicant by hand.
- You can say why the split happens before the fit.
- You can name one feature that would be leakage in a real model.

## Try this

- Change the noise from 4 to 20 and rerun. What happens to the weights and the test RMSE?
- Add a third feature that is random noise. What happens to the learned weights?

## Links

- [Thinking in Data and Features class deck]({{ site.lia_viewer_url }}{{ site.raw_pages_url }}Activities/liascript-datafeatures.md).
- [Credit score notebook](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/CreditScoreFeatureWeightEstimator.ipynb).
- [Assignment: Regression]({{ site.baseurl }}/Assignments/Regression): the weighted sum becomes a fitted line.
