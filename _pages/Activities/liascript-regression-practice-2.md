<!--
author:   William M. Mongan
language: en
narrator: US English Male

comment: Render with https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression-practice-2.md

import: https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md

link:   https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-4
        https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap

-->

# Linear and Logistic Regression: Practice, Part 2

This is part 2 of 3. Go back to [Part 1: foundations and the closed-form solution](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression-practice.md) or on to [Part 3: real data, multiclass softmax, and sums of squares](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression-practice-3.md). The in-class deck is [Linear and Logistic Regression](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression.md).

## 6. Regularization: Ridge and Lasso

### Overfitting

**Overfitting** occurs when a model learns not only the true underlying pattern in the data but also the random noise specific to the training set.  As a result, the model performs **extremely well on the training data** but **poorly on unseen (test) data**.

Mathematically, overfitting arises when the model is too **complex** relative to the amount of data or the inherent signal in the data.
In the context of polynomial regression, this often happens when we use **too many polynomial terms**:

$$
\hat{y} = \theta_0 + \theta_1 x + \theta_2 x^2 + \dots + \theta_d x^d.
$$

As the degree $d$ increases, the model gains flexibility to fit the training data almost perfectly - even to the noise - which results in **high variance** and poor generalization.

---

### Regularization: Controlling Model Complexity

**Regularization** is a technique to prevent overfitting by penalizing large coefficient values in the regression model.

The idea is to modify the loss function (Mean Squared Error) by adding a **penalty term** that grows with the magnitude of the coefficients:

$$
J(\boldsymbol{\theta}) = \frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2 + \lambda P(\boldsymbol{\theta}),
$$

where $\lambda \ge 0$ controls the strength of the penalty, and $P(\boldsymbol{\theta})$ defines the type of regularization.

---

### Ridge Regression (L2 Regularization)

**Ridge regression** adds an L2 penalty term on the coefficients:

$$
P(\boldsymbol{\theta}) = \|\boldsymbol{\theta}\|_2^2 = \sum_{j=1}^d \theta_j^2.
$$

The resulting objective function is:

$$
J_{\text{ridge}}(\boldsymbol{\theta}) = \frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2 + \lambda \sum_{j=1}^d \theta_j^2.
$$

**Key properties of Ridge:**
- Penalizes large coefficients but never sets them exactly to zero.
- Shrinks all coefficients toward zero, reducing variance but keeping all features in the model.
- Particularly useful when many features are correlated (multicollinearity), as it stabilizes the solution.

---

### Lasso Regression (L1 Regularization)

**Lasso regression** adds an L1 penalty term:

$$
P(\boldsymbol{\theta}) = \|\boldsymbol{\theta}\|_1 = \sum_{j=1}^d |\theta_j|.
$$

The resulting objective function is:

$$
J_{\text{lasso}}(\boldsymbol{\theta}) = \frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2 + \lambda \sum_{j=1}^d |\theta_j|.
$$

**Key properties of Lasso:**
- Encourages *sparsity*: some coefficients become exactly zero when $\lambda$ is large enough.
- Performs both **regularization** and **feature selection**, effectively removing irrelevant predictors from the model.
- Useful when you suspect that only a subset of features are truly informative.

---

### Comparing Ridge and Lasso

| Property | Ridge (L2) | Lasso (L1) |
|-----------|-------------|-------------|
| Penalty term | $\sum \theta_j^2$ | $\sum |\theta_j|$ |
| Coefficients | Shrunk continuously toward zero | Some driven exactly to zero |
| Feature selection | No | Yes (implicit) |
| Handles multicollinearity | Very well | Less stable when features are highly correlated |
| Optimization surface | Circular contours (smooth) | Diamond-shaped contours (sharp corners promote sparsity) |

---

### Choosing Between Them

- **Ridge** is preferred when:
  - All predictors contribute to the outcome.
  - The goal is to stabilize coefficients without eliminating features.
  - Features are highly correlated.

- **Lasso** is preferred when:
  - You expect only a few features to be truly important.
  - You want an interpretable, sparse model that performs implicit feature selection.

---

### Summary

- Overfitting occurs when a model is too complex and learns noise rather than signal.
- Regularization combats overfitting by adding a penalty to large coefficients.
- **Ridge** (L2) shrinks coefficients smoothly.
- **Lasso** (L1) can shrink some coefficients exactly to zero.
- The regularization strength $\lambda$ balances bias and variance:
  - Small $\lambda$ → less penalty, possible overfitting.
  - Large $\lambda$ → more penalty, possible underfitting.

To mitigate overfitting, we add penalties:

- **Ridge (L2)** adds $ \lambda \|\boldsymbol{\theta}\|_2^2 $.
- **Lasso (L1)** adds $ \lambda \|\boldsymbol{\theta}\|_1 $ and can drive coefficients to zero.

Here, both Ridge and Lasso were applied to show how **increasing $\lambda$ reduces test error up to a point**, after which too much regularization harms performance - demonstrating the fundamental **bias-variance tradeoff**.






---


## Theory & Derivations

**Ridge (L2) Regularization**  
$J_{\text{ridge}}=\frac{1}{n}\|\tilde{X}\theta-\mathbf{y}\|^2+\lambda\|\theta_{1:}\|_2^2$ (intercept unpenalized).

Closed form: $(\tilde{X}^\top\tilde{X}+\lambda D)^{-1}\tilde{X}^\top\mathbf{y}$ with $D=\mathrm{diag}(0,1,\dots,1)$.


**Lasso (L1) Regularization**  
$J_{\text{lasso}}=\frac{1}{n}\|\tilde{X}\theta-\mathbf{y}\|^2+\lambda\|\theta_{1:}\|_1$.

No closed form; common solvers include coordinate descent and ISTA/FISTA. Encourages sparsity.


---



### What this code does, line by line

- Sweep `alphas = [0, 0.01, 0.1, 1, 10]` to observe regularization effects.
- For each `a`:
  - **Ridge** pipeline: standardize → `Ridge(alpha=a)`; compute test RMSE and collect.
  - **Lasso** pipeline: standardize → `Lasso(alpha=a, max_iter=10000)`; compute test RMSE and collect.
- Plot RMSE vs `alpha` on a log-x scale for both methods.

#### Mathematical step
Ridge minimizes $ \|Xθ - y\|_2^2 + \lambda \|θ\|_2^2 $.

Lasso minimizes $ \|Xθ - y\|_2^2 + \lambda \|θ\|_1 $, encouraging sparsity in coefficients.

---


### Why RMSE Increased More with Lasso than with Ridge

Both Ridge and Lasso regularization modify the least-squares objective to penalize large coefficients:

- **Ridge (L2):**

  $$
  J_{\text{ridge}}(\boldsymbol{\theta}) =
  \frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2 + \lambda \sum_{j=1}^d \theta_j^2
  $$

- **Lasso (L1):**

  $$
  J_{\text{lasso}}(\boldsymbol{\theta}) =
  \frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2 + \lambda \sum_{j=1}^d |\theta_j|
  $$

Both introduce bias (pulling coefficients toward zero) in exchange for reduced variance, which helps prevent overfitting.
However, they differ in *how* they shrink the coefficients.

---

#### Ridge Shrinks Smoothly, Lasso Shrinks Abruptly

- **Ridge (L2)** applies a *quadratic* penalty.
  The gradient of the penalty increases gradually as coefficients grow, so each parameter is scaled down continuously.

- **Lasso (L1)** applies an *absolute value* penalty.
  The gradient is constant in magnitude but changes sign at zero - producing a “kink” in the loss surface.
  This shape encourages some coefficients to become **exactly zero** once the penalty exceeds a certain threshold.

---

#### In Our Example: Few Features, All Relevant

In Step 6, our model used **polynomial features of a single variable ($x, x^2, x^3$)** - and **all of them actually carry useful information** for fitting the true relationship $y = 3x + 5 + \epsilon$.

When you apply **Lasso**:
- It can *zero out* one or more of those features entirely, even though they're genuinely helpful.
- This under-representation of important terms leads to **higher bias** - the model becomes too simple.

When you apply **Ridge**:
- It merely *shrinks* the coefficients (keeps them all nonzero), so it maintains the general shape of the relationship.
- The bias increases more gently, and the model retains more predictive power.

Result:
> As $\lambda$ (or $\alpha$) grows, Lasso degrades faster because it discards useful predictors, while Ridge just dampens them.

---

#### Geometric Explanation

Imagine the contours of the MSE loss function (elliptical) and the constraint region imposed by regularization:

- Ridge's L2 constraint is **circular**:
  It favors small but nonzero coefficients.
- Lasso's L1 constraint is **diamond-shaped** with **sharp corners** at the axes:
  The optimum often hits a corner - meaning one or more coefficients become exactly zero.

Because Lasso's feasible region has corners, it “snaps” coefficients to zero sooner, introducing abrupt changes in the model and larger predictive errors when features are genuinely needed.

---

#### Statistical Perspective: Bias-Variance Tradeoff

| Method | Effect on Variance | Effect on Bias | RMSE Behavior |
|---------|-------------------|----------------|----------------|
| **Ridge** | Decreases variance smoothly | Increases bias slightly | RMSE rises slowly with $\lambda$ |
| **Lasso** | Can over-shrink (zero out terms) | Bias increases sharply | RMSE rises faster with $\lambda$ |

Lasso's sparsity property is beneficial when many features are **irrelevant**, but in your case, all features help.
Thus, it **underfits** faster than Ridge as regularization increases.

---

#### Summary

- Ridge keeps all features, merely shrinking their influence → *gentle* RMSE increase.
- Lasso can eliminate relevant features → *steeper* RMSE increase.
- In problems where most features matter, **Ridge** typically performs better.
- In high-dimensional, sparse problems (many irrelevant features), **Lasso** can outperform Ridge.

**In this example:**
Since every polynomial term contributes to the true signal, Lasso's sparsity hurts predictive accuracy more than it helps - hence the higher RMSE.





---



### What this code does, line by line

- Fit a plain `LinearRegression` on the training set.
- Compute predictions `y_pred_ols` on the test set.
- `residuals = y_test - y_hat` - signed errors.
- Scatter `y_hat` (x-axis) vs residuals (y-axis); add a horizontal 0-line to inspect patterns.

#### Diagnostic step
Randomly-scattered residuals around zero suggest model adequacy; systematic curvature, funnel shapes, or heteroscedasticity suggest misspecification or non-constant variance.





---



### Exercises

1. **Learning rate exploration:** Modify the learning rate in the gradient descent cell (e.g., `lr=0.001`, `lr=1.0`). What happens to convergence?
2. **Polynomial degree:** Change `PolynomialFeatures(degree=3)` to other degrees (e.g., 2, 5, 10). Plot training and test errors to observe under/overfitting.
3. **Heteroscedasticity:** Modify the data generation to make noise grow with `x`. How does the residual plot change?
4. **Feature scaling:** Remove `StandardScaler` from the pipeline and use `SGDRegressor`. Does training stability change?

---

## 7-B. Real-World Linear Regression with Multiple Features

The **House Price Regression** notebook extends simple linear regression to a realistic, multivariate dataset.  
It illustrates the **full supervised-learning workflow**: preprocessing, feature engineering, model training, evaluation, and diagnostics.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/HousePriceRegression.ipynb)

---

### 1. Dataset and Features

The dataset consists of numeric and categorical predictors such as:
- **Lot area**, **square footage**, **number of rooms**, **bathrooms**
- **Year built**, **garage capacity**, **neighborhood**
- The **target** is the house sale price (a continuous value).

Before modeling, the notebook:
1. Loads and inspects the data (using `pandas.describe()` and histograms).  
2. Handles missing values via imputation.  
3. Encodes categorical variables (e.g., one-hot encoding for "Neighborhood").  
4. Scales numeric features for numerical stability.

---

### 2. Model Training Pipeline

Two model families are demonstrated:

- **Ordinary Least Squares (OLS)** via `LinearRegression`
- **Regularized Regression** (`Ridge` and `Lasso`) to combat multicollinearity and overfitting.

A typical pipeline looks like this:

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

preproc = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
])

model = Pipeline([
    ("preprocess", preproc),
    ("regressor", Ridge(alpha=1.0))
])

model.fit(X_train, y_train)
```

---

### 3. Model Evaluation

The notebook reports:

- **RMSE** and **\\(R^2\\)** on both training and test sets.  
- **Cross-validation** using `cross_val_score` to assess generalization.  
- **Feature importance** (absolute coefficients) to interpret which features drive price.

```python
from sklearn.metrics import mean_squared_error, r2_score
y_pred = model.predict(X_test)
print("Test RMSE:", mean_squared_error(y_test, y_pred, squared=False))
print("Test R²:", r2_score(y_test, y_pred))
```

---

### 4. Interpretation and Diagnostics

Residual plots and error distributions help assess whether assumptions of linear regression hold:

- Linearity (residuals vs. predictions shows no pattern)  
- Homoscedasticity (variance roughly constant)  
- Normality of residuals (bell-shaped histogram)

If heteroscedasticity or outliers appear, the notebook discusses:
- Transforming the target (e.g., `np.log(price)`)  
- Robust regression alternatives (e.g., `HuberRegressor`)

---

### 5. Discussion

The **House Price Regression** example concretely connects theory to practice:
- Demonstrates **end-to-end regression** on messy, realistic data.  
- Shows **why scaling, encoding, and regularization** are essential.  
- Illustrates the **bias-variance trade-off** beyond synthetic examples.  
- Bridges academic linear models with applied data science pipelines.

[[MC]]
In a regularized regression model (like Ridge) on this dataset, increasing the parameter `alpha` will generally:
- ( ) Increase variance and decrease bias.
- (x) Decrease variance and increase bias.
- ( ) Leave both variance and bias unchanged.


---

### What this code does, line by line

- `z = np.linspace(-8, 8, 400)` - grid of input values.
- `sig = 1 / (1 + exp(-z))` - compute the logistic sigmoid.
- Plot `z` vs `sig`.

#### Mathematical step
$ \sigma(z) = 1/(1+e^{-z}) \in (0,1) $ maps real-valued scores to probabilities used in binary classification.

#### About $ z_i $

In logistic regression, the term $ z_i $ represents the **linear combination of the input features and model parameters** for the *i-th* training example.

Formally:
$$
z_i = x_i^\top \boldsymbol{\theta} = \theta_0 + \theta_1 x_{i1} + \theta_2 x_{i2} + \dots + \theta_d x_{id}.
$$

- $ z_i $ is the **raw linear score** before applying the sigmoid (logistic) function.
- It represents the **log-odds** (the logarithm of the odds ratio) of the predicted probability:
  $$
  \log\frac{\hat{p}_i}{1 - \hat{p}_i} = z_i.
  $$
- Passing $ z_i $ through the sigmoid function converts this linear score into a probability:
  $$
  \hat{p}_i = \sigma(z_i) = \frac{1}{1 + e^{-z_i}}.
  $$

---

#### Intuitive Interpretation

- $ z_i $ is a **weighted sum of inputs**, producing one scalar per observation.
- If $ z_i $ is **large and positive**, then $ \hat{p}_i \approx 1 $ (model predicts class 1).
- If $ z_i $ is **large and negative**, then $ \hat{p}_i \approx 0 $ (model predicts class 0).
- If $ z_i = 0 $, then $ \hat{p}_i = 0.5 $, meaning the model is uncertain.

---

#### Summary

- $ z_i $ is the **input to the sigmoid function**, bridging the linear model and probabilistic output.
- It is sometimes called the **logit** or **log-odds score**.
- Logistic regression transforms $ z_i $ via the sigmoid to produce probabilities, enabling binary classification while remaining linear in parameters.



---



## 9. Loss: Binary Cross-Entropy (Log Loss)

We derive the **binary cross-entropy (log loss)** used in logistic regression from first principles via **maximum likelihood**.

---

### Model and Parameterization

Let each label be $y_i \in \{0,1\}$ with features $x_i \in \mathbb{R}^d$, and define the linear score

$$
z_i = x_i^\top \boldsymbol{\theta}.
$$

Logistic regression models the class-1 probability with the **sigmoid**:

$$
\hat{p}_i \;=\; \Pr(y_i=1 \mid x_i;\boldsymbol{\theta}) \;=\; \sigma(z_i)
\;=\; \frac{1}{1 + e^{-z_i}}.
$$

Then $\Pr(y_i=0\mid x_i;\boldsymbol{\theta}) = 1 - \hat{p}_i$.

---

#### The Linear Score $z$: From Scalar to Matrix Form

For a single data point:

$$
z_i = \theta_0 + \sum_{j=1}^{d} \theta_j x_{ij}.
$$

We can express this compactly using vector notation:
$$
z_i = \mathbf{x}_i^\top \boldsymbol{\theta}.
$$

For all $n$ examples together, we define the **design matrix**:
$$
X =
\begin{bmatrix}
1 & x_{11} & x_{12} & \dots & x_{1d} \\\\
1 & x_{21} & x_{22} & \dots & x_{2d} \\\\
\vdots & \vdots & \vdots & \ddots & \vdots \\\\
1 & x_{n1} & x_{n2} & \dots & x_{nd}
\end{bmatrix},
\quad
\boldsymbol{\theta} =
\begin{bmatrix}
\theta_0 \\\\
\theta_1 \\\\
\vdots \\\\
\theta_d
\end{bmatrix}.
$$

Then:
$$
\mathbf{z} = X\boldsymbol{\theta}.
$$

In Python/NumPy:

```python
z = X @ theta  # @ means matrix multiplication
p_hat = 1 / (1 + np.exp(-z))
```

---

#### Interpretation of $z$

- $z_i$ is the **logit** or **log-odds** of the model’s prediction:
  $$
  \log \frac{\hat{p}_i}{1 - \hat{p}_i} = z_i.
  $$
- Large positive $z_i \Rightarrow \hat{p}_i \approx 1$  
  Large negative $z_i \Rightarrow \hat{p}_i \approx 0$  
  $z_i = 0 \Rightarrow \hat{p}_i = 0.5$

Thus, the linear score $z = X\theta$ acts as the bridge between the **linear model** and the **probabilistic output** via the sigmoid.

---

### Bernoulli Likelihood

Assuming i.i.d. samples, the conditional likelihood of the labels $y_1,\dots,y_n$ given $X$ and $\boldsymbol{\theta}$ is

$$
L(\boldsymbol{\theta})
= \prod_{i=1}^n \hat{p}_i^{\,y_i}\bigl(1-\hat{p}_i\bigr)^{(1-y_i)}.
$$

Taking logs (to turn products into sums) gives the **log-likelihood**:

$$
\ell(\boldsymbol{\theta})
= \sum_{i=1}^n \Bigl[\, y_i \log \hat{p}_i + (1-y_i)\log(1-\hat{p}_i) \Bigr].
$$

---

### Negative Log-Likelihood = Cross-Entropy

We **maximize** $\ell(\boldsymbol{\theta})$. Equivalently, we **minimize** its negative (the average loss):

$$
J(\boldsymbol{\theta})
= -\frac{1}{n}\,\ell(\boldsymbol{\theta})
= -\frac{1}{n}\sum_{i=1}^n \Bigl[\, y_i \log \hat{p}_i + (1-y_i)\log(1-\hat{p}_i) \Bigr].
$$

This is the **binary cross-entropy** (also called **log loss**).

---

### Expressing the Loss in Terms of $z_i$

Recall $\hat{p}_i = \sigma(z_i)$ and $1-\hat{p}_i = \sigma(-z_i)$.

Using
$\log \sigma(z) = -\log(1+e^{-z})$ and $\log(1-\sigma(z)) = -\log(1+e^{\,z})$,
we can write

$$
J(\boldsymbol{\theta})
= \frac{1}{n}\sum_{i=1}^n \Bigl[
\log\!\bigl(1+e^{-z_i}\bigr) + (1-y_i)\,z_i
\Bigr],
\quad \text{where } z_i=x_i^\top\boldsymbol{\theta}.
$$

A common alternative uses labels $\tilde{y}_i \in \{-1,+1\}$ with
$\tilde{y}_i = 2y_i-1$:

$$
J(\boldsymbol{\theta})
= \frac{1}{n}\sum_{i=1}^n \log\!\bigl(1 + e^{-\tilde{y}_i z_i}\bigr),
\qquad z_i = x_i^\top\boldsymbol{\theta}.
$$

This form highlights the **margin** $\tilde{y}_i z_i$.

---

### Gradient (First Derivative)

The logistic loss (binary cross-entropy) for one example is:
$$
\ell_i = -y_i\log \hat{p}_i - (1-y_i)\log(1-\hat{p}_i),
\quad \hat{p}_i = \sigma(z_i) = \frac{1}{1+e^{-z_i}}.
$$

#### Step 1 - Differentiate $\ell_i$ with respect to $\hat{p}_i$

$$
\frac{\partial \ell_i}{\partial \hat{p}_i}
= -\frac{y_i}{\hat{p}_i} + \frac{1 - y_i}{1 - \hat{p}_i}.
$$

#### Step 2 - Chain rule through the sigmoid

$$
\frac{\partial \hat{p}_i}{\partial z_i}
= \hat{p}_i(1 - \hat{p}_i).
$$

#### Step 3 - Combine them

$$
\frac{\partial \ell_i}{\partial z_i}
= \Bigl(-\frac{y_i}{\hat{p}_i} + \frac{1-y_i}{1-\hat{p}_i}\Bigr)
\hat{p}_i(1-\hat{p}_i)
= \hat{p}_i - y_i.
$$

#### Step 4 - Apply the chain rule to $\boldsymbol{\theta}$

Because $z_i = x_i^\top \boldsymbol{\theta}$,
$$
\frac{\partial z_i}{\partial \boldsymbol{\theta}} = x_i.
$$

Hence:
$$
\nabla_{\boldsymbol{\theta}}\ell_i = (\hat{p}_i - y_i) x_i.
$$

Averaging over all $n$ examples gives:
$$
\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta})
= \frac{1}{n}\sum_{i=1}^{n} (\hat{p}_i - y_i)x_i
= \frac{1}{n} X^\top (\hat{\mathbf{p}} - \mathbf{y}).
$$

---

#### Summary Table

| Step | Expression | Key Result |
|------|-------------|------------|
| Model | $\hat{p}_i = \sigma(x_i^\top \theta)$ | Sigmoid activation |
| Loss | $\ell_i = -y_i\log \hat{p}_i - (1-y_i)\log(1-\hat{p}_i)$ | Binary cross-entropy |
| $\partial \ell_i / \partial z_i$ | $\hat{p}_i - y_i$ | Simplified gradient wrt $z_i$ |
| Chain rule | $\partial z_i / \partial \theta = x_i$ | Linear term |
| **Final gradient** | $\displaystyle \nabla_\theta J = \frac{1}{n} X^\top(\hat{p}-y)$ | Used in gradient descent |

---

#### Implementation Note

In NumPy code:

```python
# X: (n, d+1), theta: (d+1,), y: (n,)
z = X @ theta
p = 1 / (1 + np.exp(-z))
grad = X.T @ (p - y) / len(y)
```

This gradient drives the parameter updates in logistic regression training:
$$
\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \alpha \, \nabla_\theta J.
$$

---

#### Recap

Using $\partial \hat{p}_i / \partial z_i = \hat{p}_i(1-\hat{p}_i)$ and the chain rule:
- For a single example,
  $$
  \frac{\partial}{\partial z_i}\Bigl[-y_i\log \hat{p}_i -(1-y_i)\log(1-\hat{p}_i)\Bigr]
  = \hat{p}_i - y_i.
  $$
- Then by the chain rule $\partial z_i/\partial \boldsymbol{\theta} = x_i$,
  $$
  \nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta})
  = \frac{1}{n}\sum_{i=1}^n (\hat{p}_i - y_i)\,x_i
  \;=\; \frac{1}{n}X^\top(\hat{\mathbf{p}} - \mathbf{y}),
  $$
  where $\hat{\mathbf{p}}=(\hat{p}_1,\dots,\hat{p}_n)^\top$.

This is the familiar gradient used in logistic regression training.

---

### Hessian (Second Derivative) and Convexity

For each $i$,
$$
\frac{\partial^2 J}{\partial z_i^2}
= \hat{p}_i(1-\hat{p}_i).
$$
Lifting to parameter space,
$$
\nabla^2_{\boldsymbol{\theta}} J(\boldsymbol{\theta})
= \frac{1}{n} \sum_{i=1}^n \hat{p}_i(1-\hat{p}_i)\, x_i x_i^\top
= \frac{1}{n} X^\top W X,
$$
where $W=\mathrm{diag}\bigl(\hat{p}_i(1-\hat{p}_i)\bigr)$ is positive semidefinite.
Hence $J(\boldsymbol{\theta})$ is **convex** (globally), so any local minimum is global.

---

### Numerical Stability (Practical Note)

To avoid overflow/underflow when computing $\log \hat{p}_i$ and $\log(1-\hat{p}_i)$:
- Work directly with $z_i$ using **log-sum-exp**-style identities (as above).
- Clip probabilities in code: e.g., use $\hat{p}_i^\epsilon = \min(\max(\hat{p}_i,\epsilon), 1-\epsilon)$ with small $\epsilon$ (e.g., $10^{-12}$) before taking logs.

---

### Adding Regularization (Optional)

Regularization augments the loss to mitigate overfitting:
- **L2 (Ridge)**: $J_\lambda = J + \lambda \|\boldsymbol{\theta}\|_2^2$
- **L1 (Lasso)**: $J_\lambda = J + \lambda \|\boldsymbol{\theta}\|_1$

Gradients are adjusted accordingly (subgradients for L1).

---

### Summary

- Start with a **Bernoulli** model with $\hat{p}_i=\sigma(x_i^\top\boldsymbol{\theta})$.
- **Maximize** the log-likelihood $\ell(\boldsymbol{\theta})$ or **minimize** its negative.  For labels $ y \in \{0,1\} $, predictions $ \hat{p} = \sigma(\mathbf{x}^\top \boldsymbol{\theta}) $, the **average binary cross-entropy** is:
  $$
  J(\boldsymbol{\theta}) = -\frac{1}{n}\sum_{i=1}^n \bigl[ y_i\log \hat{p}_i + (1-y_i)\log(1-\hat{p}_i) \bigr].
  $$
- The gradient is
  $$
  \nabla J = \frac{1}{n}X^\top(\hat{\mathbf{p}}-\mathbf{y}),
  $$
  and the Hessian is $(1/n)X^\top W X$, confirming **convexity**.
- This loss is the **binary cross-entropy**, the standard objective for probabilistic binary classification.





---



### What this code does, line by line

**Data generation**
- Build two Gaussian clusters (`mean0`, `mean1`) with shared covariance `cov` for classes 0 and 1.
- Stack points and labels, then randomly permute to shuffle.

**Model primitives**
- `sigmoid(z)` - logistic link for probabilities.
- `logistic_loss(theta, X, y)` - average binary cross-entropy with small `eps` for numerical stability.

**Training loop**
- Add intercept column: `X_aug = [1, x₁, x₂]`.
- `logistic_gd`:
  - Initialize `θ = 0`.
  - At each step:
    - `z = Xθ`, `p = σ(z)` - predicted probabilities.
    - Gradient of log loss: `∇ = Xᵀ(p - y)/n`.
    - Update: `θ ← θ - α ∇`.
  - Track objective to verify convergence.

**Visualization**
- Plot the loss trajectory vs iterations.
- Build a meshgrid in feature space, compute `P(y=1|x)` for each grid point, and plot filled contours as a probability map.
- Overlay samples for both classes and a colorbar.

#### Mathematical step
Binary cross-entropy: $ J(θ) = -\tfrac{1}{n}\sum [y\log p + (1-y)\log(1-p)] $, with $ p = \sigma(Xθ) $.
Gradient: $ \nabla J = X^\top(p - y)/n $.





---
