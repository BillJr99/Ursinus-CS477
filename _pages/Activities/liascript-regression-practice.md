<!--
author:   William M. Mongan
language: en
narrator: US English Male

comment: Render with https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression-practice.md

import: https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md

link:   https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-4
        https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap

-->


# Linear and Logistic Regression: Practice

This is the self-paced companion to the [Linear and Logistic Regression](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression.md) deck. It holds the full derivations, line-by-line code explanations, the House Price walkthrough with its quiz, F1 and ROC detail, regularization with `C`, multiclass logistic regression, the sums of squares, and the exercises. Use it after class.

This is part 1 of 3: the foundations, the closed-form solution, gradient descent, and the regression metrics. Continue with [Part 2: regularization and binary logistic regression](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression-practice-2.md) and [Part 3: real data, multiclass softmax, and sums of squares](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression-practice-3.md).

---
## Where Gradient Descent Comes From: micrograd

Section 4 below computes $\partial \mathcal{L}/\partial \theta$ for one specific loss and one specific model. It is worth seeing the *general* machine behind that derivative once, because every model in the rest of this course is optimized the same way. The first half of Lecture 1 of Andrej Karpathy's [*Neural Networks: Zero to Hero*](https://github.com/karpathy/nn-zero-to-hero) (MIT licensed, vendored in this repository at `files/nn-zero-to-hero`) does exactly that, starting from the definition of a derivative.

[![The spelled-out intro to neural networks and backpropagation: building micrograd (Andrej Karpathy)](https://img.youtube.com/vi/VMj-3S1tku0/0.jpg)](https://www.youtube.com/watch?v=VMj-3S1tku0)

*Video summary (text equivalent):* The opening stretch of this lecture is pure calculus made concrete. Karpathy nudges an input by a tiny $h$, measures how the output moves, and recovers the derivative numerically - then builds an object that tracks the operations used to compute a value so the same derivative can be obtained *analytically* by walking the computation backward. The payoff for this module: the "nudge the parameter downhill and repeat" loop you will implement in Section 4 is not specific to squared error or to lines; it is the chain rule applied to whatever expression you happened to write.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/karpathy/nn-zero-to-hero/blob/master/lectures/micrograd/micrograd_lecture_first_half_roughly.ipynb)

The full series, including the second half of this lecture that builds a neural network on this foundation, is linked from the Neural Networks module.

---




## Theory & Derivations

**Ordinary Least Squares (OLS)**  
Model $\hat{\mathbf{y}}=\tilde{X}\boldsymbol{\theta}$ with intercept included by $\tilde{X}=[\mathbf{1}\;X]$.

MSE: $J(\theta)=\frac{1}{n}\|\tilde{X}\theta-\mathbf{y}\|_2^2$; 

$\nabla J=\frac{2}{n}\tilde{X}^\top(\tilde{X}\theta-\mathbf{y})$.
 
Normal equations: $\tilde{X}^\top\tilde{X}\theta=\tilde{X}^\top\mathbf{y}$. Prefer QR/SVD or `lstsq` numerically.


**Ridge (L2) Regularization**  
$J_{\text{ridge}}=\frac{1}{n}\|\tilde{X}\theta-\mathbf{y}\|^2+\lambda\|\theta_{1:}\|_2^2$ (intercept unpenalized).

Closed form: $(\tilde{X}^\top\tilde{X}+\lambda D)^{-1}\tilde{X}^\top\mathbf{y}$ with $D=\mathrm{diag}(0,1,\dots,1)$.


**Lasso (L1) Regularization**  
$J_{\text{lasso}}=\frac{1}{n}\|\tilde{X}\theta-\mathbf{y}\|^2+\lambda\|\theta_{1:}\|_1$.

No closed form; common solvers include coordinate descent and ISTA/FISTA. Encourages sparsity.


**Logistic Regression**  
$\hat{p}=\sigma(X\theta)$ with $\sigma(z)=1/(1+e^{-z})$.

Loss: $J=-\frac{1}{n}\sum_i\big[y_i\log \hat{p}_i+(1-y_i)\log(1-\hat{p}_i)\big]$;

$\nabla J=\frac{1}{n}X^\top(\hat{\mathbf{p}}-\mathbf{y})$; Hessian $X^\top W X \succeq 0$.


**Pipelines & Scaling**  
Fit preprocessing **only on training data** to avoid leakage; scaling improves conditioning and convergence.


**Regression Metrics**  
RMSE is $\sqrt{\tfrac{1}{n}\sum (\hat y_i-y_i)^2}$.  

$R^2 = 1 - \tfrac{\sum (y_i-\hat y_i)^2}{\sum (y_i-\bar y)^2} = \tfrac{\mathrm{Var}(\hat y)}{\mathrm{Var}(y)}$ when the model is unbiased and includes an intercept, i.e., the **fraction of variance explained** (estimated variance / actual variance).



---




---
### What this code does, line by line

The code is the cell in the in-class deck's *The Model: A Line Through Noisy Points* section: [Linear and Logistic Regression](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression.md).

- `n = 100` - choose sample size.
- `X = 2 * np.random.rand(n, 1)` - draw `n` scalar features uniformly in `[0,2)`; shape `(n,1)` keeps the feature as a 2D array.
- `y_true = 3.0 * X[:, 0] + 5.0` - construct the noiseless linear signal with slope `3` and intercept `5`, using the x coordinates (in column `0`) of all rows of `X`
- `noise = np.random.randn(n) * 0.8` - Gaussian noise with standard deviation `0.8`.
- `y = y_true + noise` - observed targets.
- Plotting:
  - `plt.scatter(...)` - show `(x, y)` pairs.
  - Axis labels and title document the generative process.
  - `plt.legend(); plt.show()` - finalize the figure.

#### Mathematical step
We assume a data-generating model `y = θ₀ + θ₁ x + ε` with `ε ~ N(0, σ²)`. Here, `θ₀ = 5`, `θ₁ = 3`, and `σ ≈ 0.8`.



---



### What this code does, line by line

The code is the cell in the in-class deck's *The Loss: Mean Squared Error* section: [Linear and Logistic Regression](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression.md).

- Define `mse(theta0, theta1, X, y)`:
  - `y_hat = theta0 + theta1 * X[:, 0]` - compute predictions for each scalar input `x`.
  - `return np.mean((y_hat - y)**2)` - average squared error (MSE).
- `print("MSE at theta0=0, theta1=0:", ...)` - evaluate the loss at the origin.

#### Mathematical step
The objective is $ J(θ₀, θ₁) = \frac{1}{n} \sum_i (θ₀ + θ₁ x_i - y_i)^2 $. Minimizing `J` yields the OLS solution.





---


## 3. Closed-Form Solution

Here, we estimate $\theta$ parameters that model an equation to fit a line to the data.

### 3.1. Goal:

   We want to find the parameter vector
   $$
   \boldsymbol{\theta} =
   \begin{bmatrix}
   \theta_0 \\ \theta_1 \\ \vdots \\ \theta_d
   \end{bmatrix}
   $$
   that minimizes the **Mean Squared Error (MSE)** cost function:
   $$
   J(\boldsymbol{\theta}) = \frac{1}{n} \sum_{i=1}^n (\hat{y}_i - y_i)^2 = \frac{1}{n}\| X\boldsymbol{\theta} - \mathbf{y} \|_2^2.
   $$
   Here:
   - $ X $ is the **design matrix** of shape $(n, d+1)$ containing one row per observation.
     The first column of $ X $ is a column of ones (to represent the intercept term).
   - $ \mathbf{y} $ is the column vector of targets.
   - $ \hat{y} = X \boldsymbol{\theta} $ are the model predictions.

### 3.2 Create an Augmented Design Matrix $ X $ with a leading column vector $ [ 1, ..., 1 ]^\top $ for the Intercept:

In simple linear regression, we write the model as

$$
\hat{y}_i = \theta_0 + \theta_1 x_{i1} + \theta_2 x_{i2} + \dots + \theta_d x_{id}.
$$

Here, $\theta_0$ is the **intercept**, and $\theta_1, \dots, \theta_d$ are the coefficients for the features.
To express this model compactly in matrix form, we define a **design matrix** $X$ that includes a column of ones as its first column:

$$
X =
\begin{bmatrix}
1 & x_{11} & x_{12} & \dots & x_{1d} \\\\
1 & x_{21} & x_{22} & \dots & x_{2d} \\\\
\vdots & \vdots & \vdots & \ddots & \vdots \\\\
1 & x_{n1} & x_{n2} & \dots & x_{nd}
\end{bmatrix}.
$$

Then the model can be written compactly as:

$$
\hat{\mathbf{y}} = X \boldsymbol{\theta},
$$

where

$$
\boldsymbol{\theta} =
\begin{bmatrix}
\theta_0 \\\\
\theta_1 \\\\
\vdots \\\\
\theta_d
\end{bmatrix}.
$$

---

#### 3.2.1 Effect of the Augmented Design Matrix

This augmentation converts the affine model $\hat{y} = \theta_0 + X\boldsymbol{\theta}_{1:}$ into a purely linear form $\hat{y} = X'\boldsymbol{\theta}$.  It ensures that the normal equation captures both slope and intercept in a single vector, and it gives the model the flexibility to shift vertically, not just rotate or scale.

In other words, the un-augmented matrix `x[:, 0]` models the x coordinate slope, and the augmented matrix `[1 | x[:, 0]` models the y-intercept as well as the x coordinate slope.

1. **Unified Matrix Formulation:**
   By adding a leading column of ones, the intercept term $\theta_0$ becomes part of the vector $\boldsymbol{\theta}$, allowing the entire model to be expressed as a single matrix multiplication.
   Without this column, we would have to treat the intercept separately as
   $$\hat{\mathbf{y}} = X\boldsymbol{\theta} + \theta_0 \mathbf{1},$$
   which breaks the clean symmetry of the normal equation.

2. **Normal Equation Compatibility:**
   The closed-form solution
   $$
   \boldsymbol{\theta}^* = (X^\top X)^{-1} X^\top \mathbf{y}
   $$
   implicitly assumes that $X$ already includes this column of ones.
   Without it, the intercept term would not be estimated as part of the vector $\boldsymbol{\theta}$.

3. **Geometric Interpretation:**
   The column of ones corresponds to a **basis vector for constant offsets**-it allows the regression hyperplane to shift up or down to best fit the data, rather than being forced to pass through the origin.
   - Without the intercept column, the model would be constrained so that $\hat{y} = 0$ when all features are zero.
   - Including it lets the plane (or line) freely translate in the response direction, providing a better fit when the true relationship does not pass through the origin.

4. **Statistical Interpretation:**
   The intercept $\theta_0$ represents the **expected value of $y$ when all predictors are zero** (after any standardization or centering).
   Including the column of ones ensures this constant baseline is learned directly from the data.

### 3.3. Expand the cost function:
   Writing it in vector form:
   $$
   J(\boldsymbol{\theta}) = \frac{1}{n}(X\boldsymbol{\theta} - \mathbf{y})^\top (X\boldsymbol{\theta} - \mathbf{y}).
   $$
   Expanding this quadratic form:
   $$
   J(\boldsymbol{\theta}) = \frac{1}{n} \left(
       \boldsymbol{\theta}^\top X^\top X \boldsymbol{\theta}
       - 2 \mathbf{y}^\top X \boldsymbol{\theta}
       + \mathbf{y}^\top \mathbf{y}
   \right).
   $$

### 3.4. Differentiate with respect to $ \boldsymbol{\theta} $:

Here, we take the derivative of the error function $J$ with respect to $\theta$ so that we can minimize it.

---

#### 3.4.1. Start with the cost function

We define the MSE objective:

$$
J(\boldsymbol{\theta}) = \frac{1}{n} (X\boldsymbol{\theta} - \mathbf{y})^\top (X\boldsymbol{\theta} - \mathbf{y})
$$

Here:
- $X$ is an $n \times d$ design matrix,
- $\boldsymbol{\theta}$ is a $d \times 1$ parameter vector,
- $\mathbf{y}$ is an $n \times 1$ target vector,
- $(X\boldsymbol{\theta} - \mathbf{y})$ is the vector of residuals.

---

#### 3.4.2. Expand the expression

Multiply out the quadratic form:

$$
J(\boldsymbol{\theta}) = \frac{1}{n}
\left(
\boldsymbol{\theta}^\top X^\top X \boldsymbol{\theta}
- 2 \mathbf{y}^\top X \boldsymbol{\theta}
+ \mathbf{y}^\top \mathbf{y}
\right)
$$

The last term $\mathbf{y}^\top \mathbf{y}$ is constant with respect to $\boldsymbol{\theta}$ and drops out when differentiating.

---

#### 3.4.3. Use standard results from matrix calculus

1. $\displaystyle \frac{\partial}{\partial \boldsymbol{\theta}} (\boldsymbol{\theta}^\top A \boldsymbol{\theta}) = (A + A^\top)\boldsymbol{\theta}$
2. $\displaystyle \frac{\partial}{\partial \boldsymbol{\theta}} (\mathbf{b}^\top \boldsymbol{\theta}) = \mathbf{b}$

Since $A = X^\top X$ is symmetric, $(A + A^\top) = 2A$.

Therefore, the derivative of the first term of the equation is:

$$
\frac{\partial}{\partial \boldsymbol{\theta}} \big[ \boldsymbol{\theta}^\top X^\top X \boldsymbol{\theta} \big]
= 2X^\top X \boldsymbol{\theta}
$$

and the derivative of the term equation is:

$$
\frac{\partial}{\partial \boldsymbol{\theta}} \big[ -2\mathbf{y}^\top X \boldsymbol{\theta} \big]
= -2X^\top \mathbf{y}.
$$

and the derivative of $\mathbf{y}^\top \mathbf{y}$ is $0$ with respect to $\theta$, since it is a constant with respect to $\theta$.

---

#### 3.4.4. Combine the results

$$
\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta})
= \frac{1}{n} (2X^\top X \boldsymbol{\theta} - 2X^\top \mathbf{y})
$$

Simplify:

$$
\boxed{
\frac{\partial J}{\partial \boldsymbol{\theta}} = \frac{2}{n} X^\top (X\boldsymbol{\theta} - \mathbf{y})
}
$$

---

#### 3.4.5. Therefore, $\frac{\partial J}{\partial \boldsymbol{\theta}} = \frac{2}{n} X^\top (X\boldsymbol{\theta} - \mathbf{y})$

   $$
   \frac{\partial J}{\partial \boldsymbol{\theta}} = \frac{2}{n} X^\top (X\boldsymbol{\theta} - \mathbf{y}).
   $$

This equation expresses the **gradient of the Mean Squared Error (MSE)** cost function in **matrix form**, derived using results from matrix calculus.

### 3.5. Set the gradient to zero (first-order condition for a minimum):
   $$
   X^\top (X\boldsymbol{\theta} - \mathbf{y}) = 0.
   $$

   Note that $\frac{2}{n}$ drops out as they are constant.

### 3.6. Solve for $ \boldsymbol{\theta} $:
   $$
   X^\top X \boldsymbol{\theta} = X^\top \mathbf{y}.
   $$

   Provided $ X^\top X $ is invertible (i.e., $ X $ has full column rank, such that the columns of $ X $ are linearly independent),
   we can multiply both sides by $ (X^\top X)^{-1} $ to obtain the closed-form solution:
   $$
   \boxed{
   \boldsymbol{\theta}^* = (X^\top X)^{-1} X^\top \mathbf{y}.
   }
   $$

---

### 3.6.1. Interpretation:

  - **$X^\top X$ (the Gram matrix):**
    This matrix encodes the pairwise correlations (inner products) among the columns of $X$, and captures correlations among features.
    - The diagonal entries represent the sum of squares of each feature (their magnitudes).
    - The off-diagonal entries quantify how strongly two features are linearly related (their covariances).
    - When $X$ has *full column rank*, $X^\top X$ is invertible, which means the features define unique, linearly independent directions in feature space.
    - If the columns are linearly dependent, $X^\top X$ becomes singular, and the least-squares solution is not unique.

  - **$X^\top \mathbf{y}$ (feature-target covariance vector):**
    This vector measures how each feature covaries with the response variable $\mathbf{y}$.
    - Each component $x_j^\top y$ reflects how changes in feature $x_j$ align with changes in the target.
    - In essence, it quantifies how predictive each feature is with respect to $\mathbf{y}$.

  - **$(X^\top X)^{-1} X^\top$ (the pseudoinverse of $X$):**
    This product acts as a **projection operator** that maps $\mathbf{y}$ onto the subspace spanned by the columns of $X$.
    - The fitted values $\hat{\mathbf{y}} = X(X^\top X)^{-1} X^\top \mathbf{y}$ are the **orthogonal projection** of $\mathbf{y}$ onto this subspace.
    - Geometrically, this means linear regression finds the point $\hat{\mathbf{y}}$ in the column space of $X$ that lies closest to $\mathbf{y}$ in the Euclidean sense.
    - The residual vector $(\mathbf{y} - \hat{\mathbf{y}})$ is orthogonal to every column of $X$, ensuring that model errors are uncorrelated with all predictors.

  - **Intuitive summary:**
    Linear regression computes coefficients $\boldsymbol{\theta}$ so that predictions $X\boldsymbol{\theta}$ form the orthogonal projection of $\mathbf{y}$ onto the feature subspace defined by $X$.
    The term $X^\top X$ corrects for inter-feature correlations, while $X^\top \mathbf{y}$ captures the alignment between features and the target.
    Together, the expression $(X^\top X)^{-1} X^\top \mathbf{y}$ yields the parameter vector that produces the closest possible linear approximation to $\mathbf{y}$ within that subspace.

### 3.7. Closed Form Matrix Solution:

For linear regression with an intercept, the OLS solution can be written as

$$ \boldsymbol{\theta}^* = (X^\top X)^{-1} X^\top \mathbf{y}, $$

where $ X $ has a leading column of ones for the intercept.





---


## Theory & Derivations

**Ordinary Least Squares (OLS)**  
Model $\hat{\mathbf{y}}=\tilde{X}\boldsymbol{\theta}$ with intercept included by $\tilde{X}=[\mathbf{1}\;X]$.
MSE: $J(\theta)=\frac{1}{n}\|\tilde{X}\theta-\mathbf{y}\|_2^2$; $\nabla J=\frac{2}{n}\tilde{X}^\top(\tilde{X}\theta-\mathbf{y})$.
Normal equations: $\tilde{X}^\top\tilde{X}\theta=\tilde{X}^\top\mathbf{y}$. Prefer QR/SVD or `lstsq` numerically.


**Regression Metrics**  
RMSE is $\sqrt{\tfrac{1}{n}\sum (\hat y_i-y_i)^2}$.  
$R^2 = 1 - \tfrac{\sum (y_i-\hat y_i)^2}{\sum (y_i-\bar y)^2} = \tfrac{\mathrm{Var}(\hat y)}{\mathrm{Var}(y)}$ when the model is unbiased and includes an intercept,
i.e., the **fraction of variance explained** (estimated variance / actual variance).



---



### What this code does, line by line

The code is the cell in the in-class deck's *Fit 1: The Closed Form* section: [Linear and Logistic Regression](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression.md).

- `X_design = np.c_[np.ones((n, 1)), X]` - build the design matrix `X̃` by concatenating a column of ones (intercept) with `X`.
- `theta_star` = $ ( \tilde{X}^\top \tilde{X} )^{-1} \tilde{X}^\top \mathbf{y} $ - closed-form OLS using the normal equation.
- Unpack and print `θ₀`, `θ₁` with three-decimal formatting.
- Create a dense `x_line` grid and compute `y_line = θ₀ + θ₁ x_line` for plotting the fitted line.
- Scatter the data and overlay the OLS fit.
- Compute and print the MSE of the fitted model on the observed `X`.

#### Mathematical step
The normal equation solves $ \arg\min_θ \|X̃θ - y\|_2^2 $. When `X̃ᵀX̃` is invertible, $\boldsymbol{\theta}^* = ( \tilde{X}^\top \tilde{X} )^{-1} \tilde{X}^\top \mathbf{y}$.





---



## Theory & Derivations
*(General context: modeling assumptions, identifiability, optimization, diagnostics.)*


--



### What this code does, line by line

The code is the cell in the in-class deck's *Fit 2: Gradient Descent* section: [Linear and Logistic Regression](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression.md).

- Define `gradient_descent(X, y, lr, steps)`:
  - Initialize `θ₀, θ₁ = 0`.
  - Loop for `steps` iterations:
    - `y_hat = θ₀ + θ₁ x` and `err = y_hat - y` - residuals.
    - `grad0 = (2/n) * sum(err)` - derivative of MSE wrt `θ₀`.
    - `grad1 = (2/n) * sum(err * x)` - derivative wrt `θ₁`.
    - Parameter update: `θ ← θ - α ∇J` using learning rate `lr`.
    - Record `(θ₀, θ₁, current MSE)` in `history` for plotting.
  - Return final `θ` and the history array.
- Call GD with `lr=0.1`, `steps=200`, then print the solution.
- Plot `hist[:,2]` - the MSE trajectory versus iteration.

#### Mathematical step
For $ J(θ)=\frac{1}{n}\sum (θ₀+θ₁ x_i - y_i)^2 $, and $\hat y_i = θ₀+θ₁ x_i $

$ \partial J/\partial θ₀ = \tfrac{2}{n} \sum (\hat y_i - y_i) $,

$ \partial J/\partial θ₁ = \tfrac{2}{n} \sum (\hat y_i - y_i) x_i $.

**Derivation:**

Given: For $J(\theta)=\frac{1}{n}\sum_{i=1}^n (\theta_0+\theta_1 x_i - y_i)^2$, and $\hat y_i = \theta_0+\theta_1 x_i$.

We can write the residual as $r_i := \hat y_i - y_i = \theta_0 + \theta_1 x_i - y_i$, so
$$
J(\theta) \;=\; \frac{1}{n}\sum_{i=1}^n r_i^2.
$$

**Recall** by the chain rule $\frac{\partial J}{\partial \theta_i} = \frac{\partial J}{\partial r} \cdot \frac{\partial r}{\partial \theta_i}$

**Derivative w.r.t. $\theta_0$** (chain rule; $\partial r_i/\partial \theta_0 = 1$):
$$
\frac{\partial J}{\partial \theta_0}
= \frac{1}{n}\sum_{i=1}^n 2\,r_i \cdot \frac{\partial r_i}{\partial \theta_0}
= \frac{2}{n}\sum_{i=1}^n r_i
= \frac{2}{n}\sum_{i=1}^n (\hat y_i - y_i).
$$

**Derivative w.r.t. $\theta_1$** (chain rule; $\partial r_i/\partial \theta_1 = x_i$):
$$
\frac{\partial J}{\partial \theta_1}
= \frac{1}{n}\sum_{i=1}^n 2\,r_i \cdot \frac{\partial r_i}{\partial \theta_1}
= \frac{2}{n}\sum_{i=1}^n r_i\,x_i
= \frac{2}{n}\sum_{i=1}^n (\hat y_i - y_i)\,x_i.
$$

Therefore,
$$
\frac{\partial J}{\partial \theta_0} = \tfrac{2}{n} \sum_{i=1}^n (\hat y_i - y_i),
\qquad
\frac{\partial J}{\partial \theta_1} = \tfrac{2}{n} \sum_{i=1}^n (\hat y_i - y_i)\,x_i.
$$

**Stacked gradient form**:
$$
\nabla J(\theta) \;=\; 
\begin{bmatrix}
\frac{\partial J}{\partial \theta_0}\\[2pt]
\frac{\partial J}{\partial \theta_1}
\end{bmatrix}
= \frac{2}{n} \sum_{i=1}^n
\begin{bmatrix}
(\hat y_i - y_i)\\[2pt]
(\hat y_i - y_i)\,x_i
\end{bmatrix}.
$$

---



### What this code does, line by line

The code is the cell in the in-class deck's *Scaling and More Features* section: [Linear and Logistic Regression](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression.md).

- `PolynomialFeatures(degree=3, include_bias=False)` - create `[x, x², x³]` features (no extra bias term; the regressor adds intercept).
- `X_poly = poly.fit_transform(X)` - expand the single feature into polynomial features.
- `train_test_split(...)` - hold out 25% of examples for testing (random_state for reproducibility).
- `Pipeline([("scaler", StandardScaler()), ("linreg", LinearRegression())])` - standardize features, then fit OLS.  `StandardScaler` normalizes the data to a mean of `0` and standard deviation of `1`, so that the units don't matter.  It does this by calculating `x = (x - np.mean(x)) / np.std(x)`.
- `model.fit(X_train, y_train)` - estimate coefficients across the pipeline (first the `StandardScaler`, then the `LinearRegression` model).
- `y_pred = model.predict(X_test)` - generate predictions.
- Report `RMSE` and `R²` to summarize generalization.
- Plot a scatter of `True y` vs `Predicted y` and overlay the `y=x` reference line.

#### Mathematical step
Polynomial regression is still linear-in-parameters: $ \hat y = θ₀ + θ₁ x + θ₂ x^2 + θ_3 x^3 $. OLS solves for $ θ $ in the expanded feature space.  Thus, we can use linear regression to model non-linear relationships in our data.

---

### Summarizing Model Generalization with RMSE and $R^2$

We evaluated the polynomial regression model using two key metrics:

```python
print("Test RMSE:", math.sqrt(mean_squared_error(y_test, y_pred)))
print("Test R^2:", r2_score(y_test, y_pred))
```

Here, `y_test` are the true target values, and `y_pred` are the predictions from the model.

---

#### Root Mean Squared Error (RMSE)

**Definition:**

The Root Mean Squared Error measures the *average magnitude of prediction error* in the same units as the target variable:

$$
\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^n (\hat{y}_i - y_i)^2}
$$

**Interpretation:**
- RMSE tells you how far off, on average, your predictions are from the true values.
- Squaring the errors penalizes large deviations more heavily than small ones.
- Taking the square root converts the result back into the same units as the target variable.

**Why it's useful:**
- RMSE is directly interpretable in the context of the dependent variable.
- It is sensitive to outliers, making it a good general measure of prediction accuracy.
- In your notebook, if the noise added to the synthetic data has a standard deviation of about 0.8, a well-fitted model should achieve RMSE ≈ 0.8 on the test data.

---

#### Coefficient of Determination ($R^2$)

**Definition:**

The $R^2$ score measures the *proportion of variance in the target variable explained by the model*:

$$
R^2 = 1 - \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{\sum_{i=1}^n (y_i - \bar{y})^2}
$$

where $\bar{y}$ is the mean of the true $y$ values.

**Interpretation:**
- The numerator ($\sum (y_i - \hat{y}_i)^2$) is the *residual sum of squares* - the unexplained variation.
- The denominator ($\sum (y_i - \bar{y})^2$) is the *total sum of squares* - total variation in the data.
- $R^2$ represents the fraction of variance in $y$ that is captured by the model.

| $R^2$ value | Interpretation |
|---------------|----------------|
| 1.0 | Perfect fit - predictions exactly match the data |
| 0.9 | Model explains 90% of the variance |
| 0 | Model no better than predicting the mean of $y$ |
| < 0 | Model performs worse than a constant mean predictor |

**Statistical relationship:**
- For simple linear regression, $R^2$ equals the square of the correlation between true and predicted values:
  $$
  R^2 = (\text{corr}(y, \hat{y}))^2
  $$

---

#### Relationship Between RMSE and $R^2$

- **RMSE** provides an *absolute* measure of model error - “on average, how far off are we?”
- **$R^2$** provides a *relative* measure - “how much better is the model than a naive mean predictor?”

For a perfect model, RMSE → 0 and $R^2 → 1$.
If the model merely predicts the mean of $y$, RMSE ≈ standard deviation of $y$ and $R^2 = 0$.

---

#### In this Example

Our true model is $y = 3x + 5 + \epsilon$ with noise $\epsilon \sim N(0, 0.8^2)$.
Thus, for a well-fitted model:

- **RMSE** should be close to the noise level, around 0.8.
- **$R^2$** should be high (≈ 0.98 or above), indicating that the model explains nearly all variance in $y$.

---

#### Summary

| Metric | Formula | Scale | Interpretation |
|---------|----------|--------|----------------|
| RMSE | $\sqrt{\frac{1}{n} \sum (\hat{y}_i - y_i)^2}$ | Same units as $y$ | Average magnitude of prediction error |
| $R^2$ | $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ | Unitless (≤ 1) | Proportion of variance in $y$ explained by the model |

Think of RMSE and $R^2$ as two complementary perspectives:

- **RMSE:** "How far are our predictions from reality, on average?"
- **$R^2$:** "How much of the variation in the data are we actually explaining?"

Together, they provide both **quantitative** (RMSE) and **qualitative** ($R^2$) measures of model performance.





---
