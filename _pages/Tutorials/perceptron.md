---
layout: textbook
permalink: /Tutorials/Perceptron
title: 'CS477: The Perceptron'
info:
  coursenum: CS477
  purpose: "To build the perceptron by hand, watch it converge on separable data, watch it fail on XOR, and see how the SVM margin grows out of the same update rule."
  eyebrow: "Tutorial"
tags:
- machine-learning
- classification
- perceptron
- svm
---
## About This Tutorial

The perceptron is the smallest linear classifier and the ancestor of the support
vector machine. It is worth building once, by hand, because the same update rule
appears inside neural networks and because its one failure, the XOR pattern,
explains why a single line is not enough.

You will work one update by hand, run the same loop in code on two Gaussian
clusters, then run it on XOR and watch it fail. The last section connects the
perceptron to the SVM margin.

## Key Concepts

| Term | Plain-English Definition | Example You Will See |
|---|---|---|
| **Score** | The weighted sum $$z = \mathbf{w}^\top \mathbf{x} + b$$ before the threshold | $$z = 0.5 x_1 + 0.5 x_2 - 0.2$$ |
| **Update rule** | On a mistake, move the weights toward the correct side | $$\mathbf{w} \leftarrow \mathbf{w} + \eta (y - \hat{y}) \mathbf{x}$$ |
| **Linearly separable** | A single straight line can split the two classes | Two Gaussian clusters far apart |
| **XOR** | A pattern no straight line can split | $$(0,0),(1,1)$$ in class 0 and $$(0,1),(1,0)$$ in class 1 |
| **Margin** | The distance from the boundary to the nearest point | The SVM chooses the widest one |

## Part I: One Update by Hand

The perceptron predicts $$\hat{y} = 1$$ when $$z \ge 0$$ and $$\hat{y} = 0$$ when $$z < 0$$.
Start with $$\mathbf{w} = (0, 0)$$, $$b = 0$$ and learning rate $$\eta = 1$$.

Take the point $$\mathbf{x} = (1, 1)$$ with label $$y = 1$$.

1. Compute the score: $$z = 0 \cdot 1 + 0 \cdot 1 + 0 = 0$$.
2. Predict: $$z \ge 0$$, so $$\hat{y} = 1$$.
3. Error: $$y - \hat{y} = 1 - 1 = 0$$, so there is no update.

Now take $$\mathbf{x} = (1, 1)$$ with label $$y = 0$$.

1. Score: $$z = 0$$, prediction $$\hat{y} = 1$$.
2. Error: $$0 - 1 = -1$$.
3. Update: $$\mathbf{w} \leftarrow (0,0) + 1 \cdot (-1) \cdot (1,1) = (-1,-1)$$ and
   $$b \leftarrow 0 + 1 \cdot (-1) = -1$$.

The new score at the same point is $$z = -1 - 1 - 1 = -3$$, so the prediction flips
to 0. One mistake moved the line.

<details markdown="1">
<summary>Check your arithmetic</summary>

The score after the update is $$(-1)(1) + (-1)(1) + (-1) = -3$$. The point is now on
the negative side, which is what the label 0 asked for.
</details>

## Part II: The Same Loop in Code

```python
import numpy as np

def perceptron(X, y, lr=0.1, epochs=100):
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(epochs):
        for i in range(len(y)):
            y_hat = 1 if X[i] @ w + b >= 0 else 0
            err = y[i] - y_hat
            w += lr * err * X[i]
            b += lr * err
    return w, b

rng = np.random.default_rng(0)
Xa = rng.normal(loc=[2, 2], scale=0.5, size=(50, 2))
Xb = rng.normal(loc=[-2, -2], scale=0.5, size=(50, 2))
X = np.vstack([Xa, Xb]); y = np.r_[np.ones(50), np.zeros(50)]
w, b = perceptron(X, y)
print("w:", w, "b:", b)
print("accuracy:", ((X @ w + b >= 0).astype(int) == y).mean())
```

Real output on this seed:

```
w: [0.17486586 0.15051435] b: -0.1
accuracy: 1.0
```

The accuracy is 1.0 because the two clusters are linearly separable. The loop
stops moving once every point is on the right side.

## Part III: Where It Fails

Replace the clusters with XOR:

```python
X = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
y = np.array([0, 1, 1, 0])
w, b = perceptron(X, y, lr=0.1, epochs=100)
print("accuracy:", ((X @ w + b >= 0).astype(int) == y).mean())
```

Real output:

```
accuracy: 0.5
```

The loop ends at 0.5 here. No line can get all four points right; the best one gets three of four. The reason is geometric: no straight line
puts $$(0,0)$$ and $$(1,1)$$ on one side and $$(0,1)$$ and $$(1,0)$$ on the other. The
perceptron converges only on linearly separable data, and XOR is not.

## Part IV: From the Perceptron to the SVM

The perceptron stops at the first separating line it finds, even if that line
passes very close to a training point. The support vector machine keeps the same linear score
but chooses the line with the widest margin, using only the points nearest the
boundary. A wider margin leaves more room for new points that fall a little away from the training points.

## Try It Yourself

1. Change the learning rate to 0.5 and 2.0 on the Gaussian clusters. Does the
   accuracy change? Does the number of updates?
2. Run the OR pattern $$\mathbf{x} = (0,0), (0,1), (1,0), (1,1)$$ with
   $$y = 0, 1, 1, 1$$. Is it separable? What accuracy do you get?
3. Add a duplicate of one point with the opposite label to the Gaussian clusters.
   What happens to the accuracy?

<details markdown="1">
<summary>Answers</summary>

1. Neither changes: each rate makes one update and reaches accuracy 1.0. The weights start at zero, so the learning rate
   multiplies `w` and `b` by the same factor, and the line $$z = 0$$ stays where it is.
2. OR is separable, so the perceptron reaches accuracy 1.0.
3. With a duplicated contradictory point the data is no longer separable, so
   the weights never settle. One line can still get 100 of the 101 points right, but the loop may stop on a much worse one.
   Adding the first point again with label 0 ends at an accuracy of 0.485 after 100 passes.
</details>

## Further Reading

- [scikit-learn, Support Vector Machines](https://scikit-learn.org/stable/modules/svm.html)
- [Rosenblatt, The Perceptron (PDF)](https://blogs.umass.edu/brain-wars/files/2016/03/rosenblatt-1958.pdf)
