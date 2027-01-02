---
layout: textbook
permalink: /Tutorials/GradientCheckElasticNet
title: 'CS477: Gradient Checking and Elastic Net'
info:
  coursenum: CS477
  purpose: "To check a gradient numerically before you trust it, then use elastic net to combine the ridge and lasso penalties on a dataset with more features than signals."
  eyebrow: "Tutorial"
tags:
- machine-learning
- optimization
- regularization
- elastic-net
---
## About This Tutorial

A wrong gradient still trains; it just trains the wrong thing. This tutorial
checks the logistic gradient by hand and then numerically, then uses elastic net to
put the ridge and lasso penalties on the same model. The numerical check is a
habit that catches a transposed matrix or a missing average before a long run.

## Key Concepts

| Term | Plain-English Definition | Example |
|---|---|---|
| **Analytic gradient** | The derivative you write from the loss | $$\frac{1}{n}X^\top(\hat{\mathbf{p}}-\mathbf{y})$$ |
| **Numerical gradient** | The slope you measure by nudging each weight | $$(f(\theta+\epsilon)-f(\theta-\epsilon))/(2\epsilon)$$ |
| **Ridge (L2)** | Penalty $$\lambda\lVert\theta\rVert_2^2$$, shrinks smoothly | `Ridge` |
| **Lasso (L1)** | Penalty $$\lambda\lVert\theta\rVert_1$$, can zero a weight | `Lasso` |
| **Elastic net** | A mix of both, controlled by `l1_ratio` | `ElasticNet` |

## Part I: A Gradient by Hand

Take the squared-error function $$f(w) = (w-3)^2$$. Its derivative is
$$f'(w) = 2(w-3)$$, so at $$w = 5$$ the gradient is $$2(5-3) = 4$$.

The centered finite difference with $$h = 10^{-5}$$ is

$$
\frac{f(5+h) - f(5-h)}{2h}
= \frac{(2.00001)^2 - (1.99999)^2}{2\times10^{-5}}
= \frac{4.0000400001 - 3.9999600001}{2\times10^{-5}}
= \frac{0.00008}{0.00002} = 4.
$$

The numerical slope agrees with the analytic one.

Now the logistic loss on two points. With
$$\mathbf{X} = \begin{bmatrix}1 & 0\\ 1 & 1\end{bmatrix}$$,
$$\mathbf{y} = \begin{bmatrix}0\\ 1\end{bmatrix}$$ and $$\boldsymbol{\theta} = (0,0)$$:

1. $$z = \mathbf{X}\boldsymbol{\theta} = (0, 0)$$, so $$\hat{\mathbf{p}} = (0.5, 0.5)$$.
2. $$\hat{\mathbf{p}} - \mathbf{y} = (0.5, -0.5)$$.
3. $$\mathbf{X}^\top(\hat{\mathbf{p}}-\mathbf{y}) = (1\cdot0.5 + 1\cdot(-0.5),\; 0\cdot0.5 + 1\cdot(-0.5)) = (0, -0.5)$$.
4. Average over $$n=2$$: $$\nabla J = (0, -0.25)$$.

<details markdown="1">
<summary>Check the matrix product</summary>

The first component sums over both rows: $$1 \times 0.5 + 1 \times (-0.5) = 0$$.
The second uses the second column $$(0, 1)$$: $$0 \times 0.5 + 1 \times (-0.5) = -0.5$$.
</details>

## Part II: The Same Check in Code

```python
import numpy as np

def logistic_loss(theta, X, y):
    z = X @ theta
    p = 1 / (1 + np.exp(-z))
    return -np.mean(y*np.log(p + 1e-12) + (1-y)*np.log(1 - p + 1e-12))

def logistic_grad(theta, X, y):
    p = 1 / (1 + np.exp(-(X @ theta)))
    return X.T @ (p - y) / len(y)

def num_grad(f, theta, eps=1e-6):
    g = np.zeros_like(theta)
    for i in range(len(theta)):
        d = np.zeros_like(theta); d[i] = eps
        g[i] = (f(theta + d) - f(theta - d)) / (2*eps)
    return g

X = np.array([[1., 0.], [1., 1.]])
y = np.array([0., 1.])
theta = np.zeros(2)
print("analytic:", logistic_grad(theta, X, y))
print("numeric :", num_grad(lambda t: logistic_loss(t, X, y), theta))
```

Real output:

```
analytic: [ 0.   -0.25]
numeric : [ 0.   -0.25]
```

The two agree to the printed precision, so the analytic gradient is right.

## Part III: Elastic Net

Elastic net adds both penalties at once:

$$J = \text{MSE} + \lambda\big(\rho\lVert\theta\rVert_1 + (1-\rho)\lVert\theta\rVert_2^2\big).$$

In scikit-learn, `l1_ratio` is the mix $$\rho$$ and `alpha` is the overall strength $$\lambda$$, up to constant factors.

```python
from sklearn.datasets import make_regression
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_regression(n_samples=200, n_features=20, n_informative=5,
                       noise=10.0, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)

for l1 in [0.0, 0.5, 1.0]:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("net", ElasticNet(alpha=0.1, l1_ratio=l1, random_state=0, max_iter=10000)),
    ])
    pipe.fit(Xtr, ytr)
    coef = pipe.named_steps["net"].coef_
    print(f"l1_ratio={l1}: test R2={pipe.score(Xte, yte):.3f} "
          f"nonzero={(coef != 0).sum()}")
```

Real output on this seed:

```
l1_ratio=0.0: test R2=0.986 nonzero=20
l1_ratio=0.5: test R2=0.994 nonzero=19
l1_ratio=1.0: test R2=0.996 nonzero=18
```

`l1_ratio=0.0` is ridge: all 20 coefficients survive. `l1_ratio=1.0` is lasso:
two coefficients reach exactly zero. The mixed value keeps 19. The test $$R^2$$ is
high throughout because the data has five strong signals and fifteen noise
features; the penalty mainly shapes the coefficient vector.

## Try It Yourself

1. Run the gradient check at $$\boldsymbol{\theta} = (1, -1)$$ instead of $$(0,0)$$.
   Do the two gradients still agree?
2. Change `alpha` to 1.0 and 0.01. What happens to the number of nonzero
   coefficients and to the test $$R^2$$?
3. Replace `ElasticNet` with `Lasso` and `Ridge` at the matching `l1_ratio`
   endpoints and confirm they agree.

<details markdown="1">
<summary>Answers</summary>

1. Yes; the analytic and centered numerical gradients agree away from zero, and
   the gap shrinks with a smaller `eps` until floating-point error takes over.
2. With `l1_ratio=1.0`, `alpha=1.0` keeps 8 coefficients and the test $$R^2$$ stays at 0.996. With `alpha=0.01` all 20
   survive. At `l1_ratio=0.5`, `alpha=1.0` drops the test $$R^2$$ to 0.860, because the ridge part also shrinks the five
   real signals. Choose `alpha` on a validation split.
3. `l1_ratio=1.0` matches `Lasso` at the same `alpha`. `Ridge` does not divide its squared error by the number of rows,
   so `l1_ratio=0.0` with `alpha=0.1` matches `Ridge(alpha=15)`: 0.1 times the 150 training rows.
</details>

## Further Reading

- [scikit-learn, Elastic-Net](https://scikit-learn.org/stable/modules/linear_model.html#elastic-net)
