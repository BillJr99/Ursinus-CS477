<!--
author:   William M. Mongan
language: en
narrator: US English Male

comment: Render with https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression.md

import: https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md

link:   https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-4
        https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap

-->


# Linear and Logistic Regression

Linear regression predicts a number. Logistic regression predicts a probability. Both use the same machinery, a weighted sum of features, and both learn their weights by following a loss downhill.

**By the end of today you can:**

- Write the linear model and its mean squared error loss, and fit it two ways (closed form and gradient descent)
- Scale features and read RMSE and $R^2$ on held-out data
- Explain what ridge and lasso do, and what a residual plot tells you
- Turn a linear score into a probability with the sigmoid, and say why we use cross-entropy loss
- Read a confusion matrix, F1 and an ROC curve for a logistic model

**Roles:** one driver runs the notebook, one recorder writes down each loss, one checker recomputes one number on paper, and one reporter shares one disagreement. Rotate every section.

**Today's Plan**

1. The linear model and the mean squared error.
2. Two fits: the closed form and gradient descent.
3. Scaling, polynomial features, RMSE and $R^2$.
4. Ridge and lasso, and the residual plot.
5. The sigmoid, cross-entropy, and the classification metrics.

<details><summary>Speaker notes</summary>

Last time we saw that learning means choosing weights. Today we find out how. The first half is a line through points. The second half bends that line into a probability so we can classify. Derivations, extra theory and the longer explanations are in the practice deck linked on the last slide, so we can spend class time running things.

</details>

## Start Here: Three Notebooks

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/Linear_and_Logistic_Regression_Tutorial.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-and-logistic-regression-tutorial-1): [cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-and-logistic-regression-tutorial-1) [cell 2](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-and-logistic-regression-tutorial-2) [cell 3](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-and-logistic-regression-tutorial-3) [cell 4](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-and-logistic-regression-tutorial-4) [cell 5](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-and-logistic-regression-tutorial-5) [cell 6](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-and-logistic-regression-tutorial-6) [cell 7](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-and-logistic-regression-tutorial-7) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-and-logistic-regression-tutorial-8) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-and-logistic-regression-tutorial-9) [cell 10](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-and-logistic-regression-tutorial-10) [cell 11](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-and-logistic-regression-tutorial-11) [cell 12](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-and-logistic-regression-tutorial-12) [cell 13](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-and-logistic-regression-tutorial-13) [cell 14](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-and-logistic-regression-tutorial-14) [cell 15](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-and-logistic-regression-tutorial-15) <!-- code-viz link -->

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/HousePriceRegression.ipynb)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/linear_logistic_regression_demo.ipynb)

The first is the regression tutorial. The second builds house price regression from the UCI Real Estate Valuation data. The third applies linear and logistic regression to the Diabetes and Breast Cancer datasets, then compares them with support vector regression, gradient boosting and naive Bayes.

**Discuss:** The demo fits a regression model and a classification model on real data. What do you expect to change between them?

**Do:** Open the demo in Colab and skim its headings. Keep it open for the rest of class.

<details><summary>Speaker notes</summary>

Collect guesses on the board without confirming them. The later slides settle the question, so return to the guesses after the loss and sigmoid slides. This demo returns in the SVM, trees and Bayesian inference modules as a baseline.

</details>

## Setup

<!-- run: id=cs477-liascript-regression-1 viz=plain -->
```python

# Core libraries
import math
import numpy as np
import matplotlib.pyplot as plt

# Data and models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso, SGDRegressor, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import roc_curve, auc, RocCurveDisplay, precision_recall_fscore_support, classification_report
from sklearn.datasets import load_breast_cancer, load_iris

# For reproducibility
np.random.seed(42)

# Matplotlib defaults (avoid seaborn; keep neutral style for clarity)
plt.rcParams["figure.figsize"] = (6,4)
plt.rcParams["axes.grid"] = True

print("Environment ready.")
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-regression-1) <!-- code-viz link -->

**Do:** Run the cell. Every later cell on this page reuses these imports, so run it first.

<details><summary>Speaker notes</summary>

Nothing exotic here. NumPy for arrays, matplotlib for plots, scikit-learn for models and metrics. All data is synthetic or ships with scikit-learn, so no downloads are needed.

</details>

# Part I: Linear Regression

## The Model: A Line Through Noisy Points

For one feature, the model is $\hat{y} = \theta_0 + \theta_1 x$. With $d$ features it is $\hat{y} = \mathbf{x}^\top \boldsymbol{\theta}$, where $\theta_0$ is the intercept and the other $\theta_j$ weight each feature.

We start with data we generated ourselves: $y = 3x + 5$ plus Gaussian noise with standard deviation 0.8. Because we know the true answer, we can check what the model recovers.

<!-- run: id=cs477-liascript-regression-2 viz=plain setup=cs477-liascript-regression-1 -->
```python

# Generate a simple 1D synthetic dataset: y = 3x + 5 + noise
n = 100
X = 2 * np.random.rand(n, 1)  # feature in [0, 2)
theta0_true = 5.0
theta1_true = 3.0
y_true = theta1_true * X[:, 0] + theta0_true
noise = np.random.randn(n) * 0.8
y = y_true + noise

# Visualize
plt.scatter(X[:, 0], y, alpha=0.7, label="data")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Synthetic data: approximately y = 3x + 5 + noise")
plt.legend()
plt.show()
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-regression-2) <!-- code-viz link -->

**Discuss:** If you draw the best line through this cloud by eye, what slope and intercept would you read off?

**Do:** Run the cell, write down your eyeball estimate, and keep it for the next slide.

<details><summary>Speaker notes</summary>

The line `X = 2 * np.random.rand(n, 1)` draws a hundred values of x between 0 and 2, and `y = y_true + noise` adds the noise. The model we assume is $y = \theta_0 + \theta_1 x + \varepsilon$, with $\theta_0 = 5$, $\theta_1 = 3$ and noise of about 0.8. Keep the shape `(n, 1)` in mind: scikit-learn wants features as a 2D array even when there is one feature.

</details>

## The Loss: Mean Squared Error

How wrong is a candidate line? Average the squared miss:

$$ J(\theta_0, \theta_1) = \frac{1}{n} \sum_{i=1}^n \big(\hat{y}_i - y_i\big)^2. $$

Minimizing $J$ gives the **ordinary least squares** (OLS) fit.

```python

def mse(theta0, theta1, X, y):
    y_hat = theta0 + theta1 * X[:, 0]
    return np.mean((y_hat - y)**2)

print("MSE at theta0=0, theta1=0:", mse(0, 0, X, y))
```

**Discuss:** Why square the errors instead of just adding them up?

**Do:** Run the cell. Then change the two zeros in the `mse(0, 0, X, y)` call to values near 5 and 3, and watch the loss drop.

<details><summary>Speaker notes</summary>

Give pairs a minute and listen for their reasons. Do not supply the reason; ask a follow-up if they stop at "it is better". When they run the cell, check that they read the printed number before and after changing the weights. Ask what loss they would expect at the best possible line, given how the data was generated.

</details>

## Fit 1: The Closed Form

Stack a column of ones in front of $X$ so the intercept becomes just another weight. Set the gradient of $J$ to zero:

$$ \nabla J = \frac{2}{n} X^\top (X\boldsymbol{\theta} - \mathbf{y}) = 0 \;\Longrightarrow\; \boldsymbol{\theta}^* = (X^\top X)^{-1} X^\top \mathbf{y}. $$

This needs $X^\top X$ to be invertible, which means no feature is a copy or combination of the others. In practice, use `np.linalg.lstsq` or QR rather than an explicit inverse.

```python

# Build design matrix with intercept
X_design = np.c_[np.ones((n, 1)), X]  # [1, x]
theta_star = np.linalg.inv(X_design.T @ X_design) @ (X_design.T @ y)

theta0_star, theta1_star = theta_star
print(f"Closed-form solution: theta0={theta0_star:.3f}, theta1={theta1_star:.3f}")
print(f"Estimated model equation: y = {theta1_star:.3f} x + {theta0_star:.3f}")
print(f"True equation: y = {theta1_true:.3f} x + {theta0_true:.3f}")

# Plot fitted line and true line
x_line = np.linspace(0, 2, 100)
y_line_fit = theta0_star + theta1_star * x_line
y_line_true = theta0_true + theta1_true * x_line

plt.scatter(X[:, 0], y, alpha=0.6, label="Data points")
plt.plot(x_line, y_line_fit, label="OLS fit (estimated)", linewidth=2)
plt.plot(x_line, y_line_true, label="True line (noise-free)", linestyle="--", color="red")
plt.xlabel("x")
plt.ylabel("y")
plt.title("OLS Fit vs True Model Line")
plt.legend()
plt.show()

print("MSE (closed form):", mean_squared_error(y, theta0_star + theta1_star * X[:,0]))
```

**Discuss:** How close do you expect the fitted slope and intercept to be to 3 and 5? Why not exact?

**Do:** Run it and compare with your eyeball estimate from earlier.

<details><summary>Speaker notes</summary>

Ask for numeric guesses before anyone runs the cell, and write them down. Listen for "exact" versus "close", and push for a reason either way. One sentence of geometry is enough here: the fitted values are the orthogonal projection of y onto the span of the columns of X. The full derivation, step by step, is in the practice deck.

</details>

## Fit 2: Gradient Descent

The inverse costs about $O(d^3)$, which is too slow for many features. So we walk downhill instead. At each step we move against the gradient by a small amount set by the **learning rate** $\alpha$:

$$ \boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \alpha \nabla J. $$

A large $\alpha$ takes big steps and needs fewer of them, but it can jump over the minimum.

```python

def gradient_descent(X, y, lr=0.1, steps=200):
    theta0, theta1 = 0.0, 0.0
    history = []
    for t in range(steps):
        y_hat = theta0 + theta1 * X[:, 0]
        err = y_hat - y
        grad0 = (2/len(X)) * np.sum(err)
        grad1 = (2/len(X)) * np.sum(err * X[:, 0])
        theta0 -= lr * grad0
        theta1 -= lr * grad1
        history.append((theta0, theta1, np.mean(err**2)))
    return theta0, theta1, np.array(history)

theta0_gd, theta1_gd, hist = gradient_descent(X, y, lr=0.1, steps=200)

print(f"GD solution: theta0={theta0_gd:.3f}, theta1={theta1_gd:.3f}")
plt.plot(hist[:,2])
plt.xlabel("Iteration")
plt.ylabel("Mean Squared Error (MSE) or Loss")
plt.title("Gradient Descent Convergence")
plt.show()
```

**Discuss:** Predict what the loss curve looks like when $\alpha$ is far too large.

**Do:** Run it. Then try `lr=0.001` and `lr=1.0` and describe each curve.

<details><summary>Speaker notes</summary>

Have students predict the curve before they change `lr`. Circulate while they try the two rates, and ask each person to describe each curve in words and then say which part of the update rule produced it. Watch for students who read only the final numbers and skip the plot. This loop is the one that trains every model in the rest of the course. The partial derivatives, with the chain rule written out, are in the practice deck, along with the micrograd lecture that builds the general machine from scratch.

</details>

## Scaling and More Features

Gradient methods work better when features have similar scales. We also move from one feature to several by adding $x^2$ and $x^3$ as new columns.

```python

# Build polynomial features up to degree 3
poly = PolynomialFeatures(degree=3, include_bias=False)
X_poly = poly.fit_transform(X)  # [x, x^2, x^3]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.25, random_state=42)

# Pipeline: Standardize -> Linear Regression
model = Pipeline([
    ("scaler", StandardScaler()),
    ("linreg", LinearRegression())
])
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Test RMSE:", math.sqrt(mean_squared_error(y_test, y_pred)))
print("Test R^2:", r2_score(y_test, y_pred))

# Plot predictions against ground truth on test set
plt.scatter(y_test, y_pred, alpha=0.7)
plt.xlabel("True y")
plt.ylabel("Predicted y")
plt.title("Polynomial Linear Regression: Predictions vs True")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()])  # y=x line
plt.show()
```

Two numbers summarize held-out error:

- **RMSE** $= \sqrt{\tfrac{1}{n}\sum (\hat y_i - y_i)^2}$ is the typical miss, in the units of $y$.
- $R^2 = 1 - \dfrac{\sum (y_i-\hat y_i)^2}{\sum (y_i-\bar y)^2}$ is the fraction of variance the model explains.

**Discuss:** Is this test RMSE good? What would you compare it to?

**Do:** Run it, then change the degree from 3 to 2, 5 and 10. How do test RMSE and $R^2$ move?

<details><summary>Speaker notes</summary>

Ask what the test number should be compared against, and watch for students who evaluate on training data. The scaler sits inside the pipeline, so it is fit on training data only. The longer treatment of RMSE and R squared is in the practice deck.

</details>

## Regularization: Ridge and Lasso

A flexible model can chase noise. **Regularization** adds a penalty on the weights so the model has to earn each one.

| | Ridge (L2) | Lasso (L1) |
|---|---|---|
| Penalty | $\lambda \lVert\theta\rVert_2^2$ | $\lambda \lVert\theta\rVert_1$ |
| Effect | shrinks all weights smoothly | can push some weights to exactly 0 |
| Closed form | yes | no (coordinate descent) |

The intercept is not penalized. The strength is called `alpha` in scikit-learn.

```python

alphas = [0.0, 0.01, 0.1, 1.0, 10.0]
rmse_ridge = []
rmse_lasso = []

for a in alphas:
    ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=a))])
    ridge.fit(X_train, y_train)
    ypr = ridge.predict(X_test)
    rmse_ridge.append(math.sqrt(mean_squared_error(y_test, ypr)))

    lasso = Pipeline([("scaler", StandardScaler()), ("lasso", Lasso(alpha=a, max_iter=10000))])
    lasso.fit(X_train, y_train)
    ypl = lasso.predict(X_test)
    rmse_lasso.append(math.sqrt(mean_squared_error(y_test, ypl)))

plt.plot(alphas, rmse_ridge, marker="o", label="Ridge RMSE")
plt.plot(alphas, rmse_lasso, marker="o", label="Lasso RMSE")
plt.xscale("log")
plt.xlabel("alpha (regularization strength)")
plt.ylabel("RMSE (test)")
plt.title("Effect of Regularization on Test Error")
plt.legend()
plt.show()
```

**Discuss:** When would you pick lasso over ridge?

**Do:** Run it and compare the two curves as `alpha` grows. Which one hurts test error sooner on this data, and why might that be?

<details><summary>Speaker notes</summary>

Take a few answers to the Discuss question before they run the cell, and ask for a reason, not a verdict. In the Do, make sure teams compare the two curves at the same alpha values. Common mistake: assuming a bigger penalty means a better fit. Introduce the bias and variance vocabulary only after students have described the curves in their own words. The practice deck has the geometric explanation with the diamond and the circle.

</details>

## Diagnostics: Residual Plots

A residual is $y - \hat{y}$. Plot residuals against predictions. A good fit looks like random scatter around zero.

```python

ols = LinearRegression().fit(X_train, y_train) # ordinary least squares
y_pred_ols = ols.predict(X_test)
residuals = y_test - y_pred_ols

plt.scatter(y_pred_ols, residuals, alpha=0.7)
plt.axhline(0, linestyle="--")
plt.xlabel("Predicted y (OLS)")
plt.ylabel("Residual (y - y_hat)")
plt.title("Residual Plot")
plt.show()
```

**Discuss:** What would a curve in the residuals tell you? What would a funnel shape tell you?

**Do:** Run it. Then make the noise in the data grow with $x$ and see how the plot changes.

<details><summary>Speaker notes</summary>

Have teams sketch the shapes before they run the cell, and predict the new plot before the noise grows with x. Ask what pattern would count as not random and what they would try next. The House Price notebook walks through this on messy data.

</details>

# Part II: Logistic Regression

## From Regression to Classification

A straight line is a poor model for yes or no. Instead we keep the linear score $z = \mathbf{x}^\top\boldsymbol{\theta}$ and squash it into a probability with the **sigmoid**:

$$ \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad p(y=1 \mid \mathbf{x}) = \sigma(\mathbf{x}^\top \boldsymbol{\theta}). $$

The score $z$ is the **log-odds**. A large positive $z$ gives a probability near 1, a large negative $z$ gives near 0, and $z = 0$ gives exactly 0.5.

<!-- run: id=cs477-liascript-regression-9 viz=plain setup=cs477-liascript-regression-1 -->
```python

# Visualize the sigmoid
z = np.linspace(-8, 8, 400)
sig = 1.0 / (1.0 + np.exp(-z))
plt.plot(z, sig)
plt.xlabel("z")
plt.ylabel("sigma(z)")
plt.title("Sigmoid Function")
plt.show()
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-regression-9) <!-- code-viz link -->

**Discuss:** Why does a probability model need an S-shaped curve and not a line?

**Do:** Run it. Find the $z$ where the curve crosses 0.5.

<details><summary>Speaker notes</summary>

Give a minute on the Discuss question and ask for a reason. If nobody mentions it, ask what range a line can take. Watch for students who read the score z as a probability. For the Do, have them read the crossing off the plot, then confirm it by evaluating the function at that value. Tie the 0.5 threshold to the decision boundary only after they have found it themselves.

</details>

## The Loss: Cross-Entropy

Squared error is a poor fit for probabilities. We use **binary cross-entropy**, which is the negative log-likelihood of the labels:

$$ J = -\frac{1}{n}\sum_i\big[y_i\log \hat{p}_i+(1-y_i)\log(1-\hat{p}_i)\big]. $$

It measures how surprised the model is by the true labels. A confident wrong answer costs a lot. The gradient has the same shape as before:

$$ \nabla J = \frac{1}{n}X^\top(\hat{\mathbf{p}}-\mathbf{y}). $$

**Discuss:** What is the loss for one example with $y = 1$ if the model says $\hat{p} = 0.99$? If it says $0.01$?

**Do:** Compute both on paper. The log is natural, and $\ln 0.99 \approx -0.01$, $\ln 0.01 \approx -4.6$.

<details><summary>Speaker notes</summary>

Give a few minutes of paper work; the log values are on the slide. Check that each person computes both cases and compares them, then ask what the comparison says about the model. Common slips: using log base 10, or dropping the minus sign. The derivation, the Hessian and numerical stability tricks are in the practice deck.

</details>

## Fit It From Scratch

We generate two clusters in 2D and run gradient descent on the cross-entropy loss. The cell then draws the decision boundary.

<!-- run: id=cs477-liascript-regression-10 viz=plain setup=cs477-liascript-regression-1 -->
```python

# Synthetic binary classification data
n = 300
mean0, mean1 = np.array([0, 0]), np.array([2, 2])
cov = np.array([[1.0, 0.2],[0.2, 1.0]])
X0 = np.random.multivariate_normal(mean0, cov, size=n//2)
X1 = np.random.multivariate_normal(mean1, cov, size=n//2)
X_bin = np.vstack([X0, X1])
y_bin = np.hstack([np.zeros(n//2, dtype=int), np.ones(n//2, dtype=int)])

# Shuffle
perm = np.random.permutation(n)
X_bin, y_bin = X_bin[perm], y_bin[perm]

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def logistic_loss(theta, X, y):
    z = X @ theta
    p = sigmoid(z)
    eps = 1e-12
    return -np.mean(y * np.log(p + eps) + (1-y)*np.log(1 - p + eps))

def logistic_gd(X, y, lr=0.1, steps=500):
    theta = np.zeros(X.shape[1])
    history = []
    for t in range(steps):
        z = X @ theta
        p = sigmoid(z)
        grad = X.T @ (p - y) / len(y)
        theta -= lr * grad
        history.append(logistic_loss(theta, X, y))
    return theta, np.array(history)

# Add intercept term
X_aug = np.c_[np.ones((n, 1)), X_bin]
theta, hist = logistic_gd(X_aug, y_bin, lr=0.2, steps=500)

print("Final loss:", hist[-1])

plt.plot(hist)
plt.xlabel("Iteration")
plt.ylabel("Log loss")
plt.title("Logistic Regression (from scratch) - Convergence")
plt.show()

# Visualize decision boundary
xx, yy = np.meshgrid(np.linspace(X_bin[:,0].min()-1, X_bin[:,0].max()+1, 200),
                     np.linspace(X_bin[:,1].min()-1, X_bin[:,1].max()+1, 200))
grid = np.c_[np.ones((xx.size, 1)), xx.ravel(), yy.ravel()]
probs = sigmoid(grid @ theta).reshape(xx.shape)

plt.contourf(xx, yy, probs, levels=np.linspace(0,1,11), alpha=0.6)
plt.scatter(X_bin[y_bin==0,0], X_bin[y_bin==0,1], label="class 0", alpha=0.8)
plt.scatter(X_bin[y_bin==1,0], X_bin[y_bin==1,1], label="class 1", alpha=0.8)
plt.colorbar(label="P(y=1 | x)")
plt.legend(); plt.title("Decision Boundary (from scratch)")
plt.show()
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-regression-10) <!-- code-viz link -->

**Discuss:** Where will the boundary go if we slide the two clusters closer together?

**Do:** Run it. Then shift one cluster toward the other in the data generation and rerun.

<details><summary>Speaker notes</summary>

Take predictions about the boundary before they edit the data, then have them shift the cluster and compare. Ask what each fitted parameter means for its feature, and listen for both sign and size. Watch for students who change the clusters but forget to rerun the earlier cells.

</details>

## Seeing Probabilities on the Sigmoid

We now plot each training point at its score $z_i$: the true label (0 or 1), and the model's predicted probability, along the sigmoid curve.

<!-- run: id=cs477-liascript-regression-11 viz=plain setup=cs477-liascript-regression-1,cs477-liascript-regression-10 -->
```python
# Assumes from Step 10:
# - X_bin: shape (n, 2), the 2D synthetic features
# - y_bin: shape (n,), binary labels {0,1}
# - X_aug: shape (n, 3) with an intercept column: X_aug = np.c_[np.ones((n, 1)), X_bin]
# - theta: shape (3,), learned by logistic_gd
# - sigmoid(z) function is already defined

# Compute linear scores z_i and predicted probabilities p_i
z = X_aug @ theta                 # shape (n,)
p = sigmoid(z)                    # predicted P(y=1 | x)

# Prepare a smooth grid over z to draw the sigmoid curve
z_grid = np.linspace(z.min() - 2, z.max() + 2, 400)
sig_grid = sigmoid(z_grid)

plt.figure(figsize=(8, 5))

# 1) Plot the model's sigmoid in (z, sigma(z)) space
plt.plot(z_grid, sig_grid, linewidth=2, label="Sigmoid model: σ(z) = 1/(1+e^{-z})")

# 2) Plot true labels at their corresponding z positions (with tiny jitter for visibility)
rng = np.random.default_rng(0)
jitter = (rng.random(len(y_bin)) - 0.5) * 0.04  # small vertical jitter
plt.scatter(z, y_bin + jitter, s=50, alpha=0.75, edgecolor="k",
            label="True class (0/1) at z_i", c=y_bin, cmap="bwr")

# 3) Plot predicted probabilities at the same z positions
plt.scatter(z, p, s=40, marker="x", color="black", label="Predicted probability ŷ = σ(z_i)")

# Formatting
plt.title("Logistic Regression: True Labels and Predicted Probabilities vs Linear Score z")
plt.xlabel("Linear score z = xᵀθ")
plt.ylabel("Probability / Class")
plt.ylim(-0.1, 1.1)
plt.legend()
plt.grid(True)
plt.show()

# θ includes the intercept θ₀ followed by one weight per feature (θ₁, θ₂, …)
print("Fitted parameters (theta):", theta)

# Example equation for the model:
# log-odds( P(y=1 | x) ) = θ₀ + θ₁*x₁ + θ₂*x₂ + … + θ_d*x_d
eq_terms = [f"{theta[j]:.3f}*x{j}" for j in range(1, len(theta))]
equation = f"log( p / (1 - p) ) = {theta[0]:.3f} + " + " + ".join(eq_terms)
print("\nEstimated logistic model:\n", equation)
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-regression-11) <!-- code-viz link -->

**Discuss:** Which points sit in the steep middle of the curve, and what does that say about them?

**Do:** Run it. Find a point whose true label disagrees with its predicted probability.

<details><summary>Speaker notes</summary>

Ask students to point at points on the plot, not just describe them. Pairs may disagree about which point to pick; that argument is the learning. Ask for the point's position and its probability, and ask where the 0.5 line sits relative to it.

</details>

## Logistic Regression on Real Data

The Breast Cancer Wisconsin dataset has ten measurements of each cell nucleus, such as radius, texture, area and concavity, with a benign or malignant label. We scale, fit, and then judge the model with a **confusion matrix**, **precision, recall and F1**, and the **ROC curve**.

```python

data = load_breast_cancer()
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

pipe = Pipeline([
    ("scaler", StandardScaler(with_mean=True)),
    ("logreg", LogisticRegression(max_iter=500, C=1.0)) # C is inverse regularization strength
])
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
y_prob = pipe.predict_proba(X_test)[:,1]

print("Classification Report:\n")
print(classification_report(y_test, y_pred, target_names=data.target_names))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=[0,1])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["malignant","benign"])
disp.plot()
plt.title("Confusion Matrix")
plt.show()

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
RocCurveDisplay.from_predictions(y_test, y_prob, name="LogisticRegression")
plt.title(f"ROC Curve (AUC = {roc_auc:.3f})")
plt.show()
```

- **Precision:** of the cases we flagged, how many were right.
- **Recall:** of the real cases, how many we caught.
- **F1:** one number that is high only when both are.
- **ROC and AUC:** sweep the threshold from 0 to 1 and plot true positive rate against false positive rate. AUC near 1 means the model ranks positives above negatives well; 0.5 means chance.

`C` is the inverse of the regularization strength: a larger `C` means less regularization.

**Discuss:** For cancer screening, which is worse here, a false negative or a false positive? What does that say about the 0.5 threshold?

**Do:** Run it. Read the confusion matrix, then say in a sentence what the AUC tells you that accuracy does not.

<details><summary>Speaker notes</summary>

Let teams argue the cost question, and press for who bears each kind of error. For the AUC sentence, collect two or three and ask what accuracy would miss if one class were rare. Watch for students who treat 0.5 as fixed. The practice deck goes deeper on F1 and support, ROC reading, the effect of C, and multiclass logistic regression with softmax on the iris data.

</details>

## Check Yourself

The closed-form OLS solution is:

[( )] $(X^\top X)^{-1}X^\top \mathbf{y}$, with no column of ones.
[(X)] $(X^\top X)^{-1}X^\top \mathbf{y}$, with a column of ones in $X$.
[( )] $X^\top(X X^\top)^{-1}\mathbf{y}$.
[( )] $(X^\top X)X^\top \mathbf{y}$.

Gradient descent moves the weights:

[( )] along the gradient.
[(X)] against the gradient.
[( )] by a fixed amount each step.
[( )] only when the loss is zero.

A test $R^2$ of $-0.3$ means:

[( )] the model explains 30% of the variance.
[( )] the model is perfect.
[(X)] the model is worse than predicting the test mean.
[( )] the features are scaled wrong.

Ridge differs from lasso because ridge:

[( )] can zero out coefficients.
[(X)] shrinks coefficients but keeps them nonzero.
[( )] has no closed form.
[( )] uses the $L_1$ norm.

The sigmoid maps a score $z$ to:

[( )] a value in $(-\infty, \infty)$.
[(X)] a probability in $(0, 1)$.
[( )] a class label.
[( )] a negative loss.

<details><summary>Speaker notes</summary>

Collect answers before confirming. For the $R^2$ question, have them say what the mean predictor scores. For ridge and lasso, have them sketch the two constraint shapes.

</details>

## Exercises

1. Refit the synthetic line with a learning rate of 0.01 and 0.5 and compare the loss curves.
   *You've succeeded when:* both curves fall, and you can say which rate overshoots or crawls.
2. Change the polynomial degree from 3 to 1, 2, 5 and 10 and record train and test RMSE.
   *You've succeeded when:* train RMSE falls as the degree grows while test RMSE turns, and you name the turning degree.
3. Fit ridge and lasso at $\alpha = 0.01, 0.1, 1, 10$ and record which coefficients reach exactly zero.
   *You've succeeded when:* lasso zeros at least one coefficient and ridge does not, and you can say why.
4. Move the classification threshold from 0.5 to 0.3 and read the new precision and recall.
   *You've succeeded when:* recall rises and precision falls, and you can say which mistakes each number counts.

<details><summary>Speaker notes</summary>

If you only do one, do number 2. It shows the bias-variance turn with the numbers in front of them.

</details>

A numerical gradient check and an elastic net that mixes ridge and lasso are worked in [Gradient Check and Elastic Net](https://www.billmongan.com/Ursinus-CS477/Tutorials/GradientCheckElasticNet).

## Reflection

**Personal:** A time a model looked better on training data than on new data. What would you check first now?

**Technical:** When is a high $R^2$ or a high AUC still not enough to trust a model, and what would you report beside it?

**Societal:** A regression model used to set prices or screen applicants. Who is harmed when the training data carries the past?

## Summary and What Comes Next

- **Linear regression** predicts a number, minimizes MSE (closed form or gradient descent), and needs scaling, regularization and diagnostics.
- **Logistic regression** predicts a probability, minimizes cross-entropy, and is judged by confusion matrices, precision, recall, F1 and ROC/AUC.
- Both are generalized linear models: they differ in the link (identity versus logit) and the loss.

**Discuss:** What stayed the same between the two halves of today? What changed?

**Do:** For self-paced work, open the practice deck: [Linear and Logistic Regression: Practice (after class)](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression-practice.md). It holds the derivations, longer explanations, the House Price walkthrough with a quiz, F1 and ROC detail, regularization with `C`, multiclass, and exercises. It is split into [Part 2: regularization and binary logistic regression](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression-practice-2.md) and [Part 3: real data, multiclass softmax, and sums of squares](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression-practice-3.md).

<details><summary>Speaker notes</summary>

Make two columns on the board, same and changed, and fill them from student answers before you point at anything. Connect forward to neural networks only after students have named the pieces. If you only do one thing after class, work the exercises in Parts 2 and 3 of the practice deck: vary the learning rate, the polynomial degree and the classification threshold.

</details>
