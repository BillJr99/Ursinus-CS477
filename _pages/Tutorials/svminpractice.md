---
layout: textbook
permalink: /Tutorials/SvmInPractice
title: 'CS477: Artificial Intelligence and Machine Learning - SVMs in Practice'
info:
  coursenum: CS477
  purpose: "To compute a margin by hand, then train an SVM in scikit-learn, read the support vectors, and tune C and gamma on a validation split."
  eyebrow: "Tutorial"
tags:
- machine-learning
- svm
- kernels
- model-selection
---
## About This Tutorial

A support vector machine draws the widest possible margin between two classes.
This tutorial computes one margin by hand, then trains an SVM on the moons data,
plots the boundary with its support vectors, and tunes $$C$$ and $$\gamma$$ with a grid
search. The by-hand margin makes the support-vector count mean something.

## Key Concepts

| Term | Plain-English Definition | Example |
|---|---|---|
| **Margin** | The distance from the boundary to the nearest point | Two points 2 apart give margin 1 |
| **Support vector** | A training point that touches the margin and defines it | The two nearest points |
| **$$C$$** | The cost of a margin violation; large $$C$$ fits tighter | `C=100` |
| **$$\gamma$$** | The RBF kernel width; large $$\gamma$$ is wiggly | `gamma=10` |
| **Scaling** | Standardizing features before the kernel | `StandardScaler` |

## Part I: One Margin by Hand

Take two points: $$\mathbf{x}_1 = (0,0)$$ with $$y_1 = -1$$ and $$\mathbf{x}_2 = (2,0)$$
with $$y_2 = +1$$. The widest boundary is the vertical line $$x = 1$$.

Write it as $$f(\mathbf{x}) = w x + b$$ with $$w = 1$$ and $$b = -1$$:

- $$f(0) = -1$$, so $$y_1 f(0) = (-1)(-1) = 1$$.
- $$f(2) = 1$$, so $$y_2 f(2) = (1)(1) = 1$$.

Both points sit exactly on the margin, so both are support vectors. The margin
width is $$1/\lVert w \rVert = 1$$. No other line through the gap can be farther
from both points.

<details markdown="1">
<summary>Why is the margin $$1/\lVert w\rVert$$?</summary>

The distance from a point to the line $$\mathbf{w}^\top\mathbf{x}+b=0$$ is
$$|\mathbf{w}^\top\mathbf{x}+b|/\lVert\mathbf{w}\rVert$$. At a support vector the
numerator is 1, so the distance is $$1/\lVert\mathbf{w}\rVert$$.
</details>

## Part II: An SVM in Code

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = make_moons(n_samples=300, noise=0.2, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=0)),
])
pipe.fit(Xtr, ytr)
print("test accuracy:", pipe.score(Xte, yte))

sv = pipe.named_steps["svm"].support_vectors_
print("support vectors:", len(sv))

xx, yy = np.meshgrid(np.linspace(X[:,0].min()-0.5, X[:,0].max()+0.5, 300),
                     np.linspace(X[:,1].min()-0.5, X[:,1].max()+0.5, 300))
Z = pipe.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
plt.contourf(xx, yy, Z, alpha=0.3)
plt.scatter(Xtr[:,0], Xtr[:,1], c=ytr, cmap="bwr", edgecolor="k")
plt.scatter(sv[:,0], sv[:,1], facecolors="none", edgecolors="k", s=120, linewidths=2)
plt.title("SVM boundary and support vectors")
plt.show()
```

Real output on this seed:

```
test accuracy: 0.9866666666666667
support vectors: 58
```

The circled points are the support vectors. They sit on the margin and are the
only training points the boundary depends on; deleting any other point would not
move it.

## Part III: Tuning $$C$$ and $$\gamma$$

$$C$$ trades margin width against violations; $$\gamma$$ sets how far each point's
influence reaches. Tune both on a validation split, not on the test set.

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = make_moons(n_samples=300, noise=0.2, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", random_state=0)),
])
grid = GridSearchCV(pipe,
                    {"svm__C": [0.1, 1, 10], "svm__gamma": [0.1, 1, 10]},
                    scoring="accuracy",
                    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=0))
grid.fit(Xtr, ytr)
print("best:", grid.best_params_, "cv:", round(grid.best_score_, 3))
print("test:", round(grid.score(Xte, yte), 3))
```

Real output on this seed:

```
best: {'svm__C': 1, 'svm__gamma': 10} cv: 0.969
test: 0.987
```

The best corner is at $$\gamma = 10$$, the upper edge of the grid, so a wider grid
could be tried; $$C = 1$$ is in the middle.

## Try It Yourself

1. Set `C=100` and `gamma=10` and look at the boundary and the support-vector
   count. What do you notice?
2. Remove the `StandardScaler` and refit. Does the accuracy change?
3. Replace `kernel="rbf"` with `kernel="linear"` and compare the test accuracy.

<details markdown="1">
<summary>Answers</summary>

1. A large $$C$$ and $$\gamma$$ make a wiggly boundary with few support vectors and
   lower held-out accuracy: the model chases individual points.
2. Yes. The RBF kernel uses squared distances, so a feature with a large range
   dominates; scaling usually raises the accuracy.
3. The linear kernel scores much lower on the moons, because no straight line
   separates the two crescents.
</details>

## Further Reading

- [scikit-learn, Support Vector Machines](https://scikit-learn.org/stable/modules/svm.html)
- [scikit-learn, RBF SVM parameters](https://scikit-learn.org/stable/auto_examples/svm/plot_rbf_parameters.html)
