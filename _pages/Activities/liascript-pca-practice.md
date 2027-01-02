<!--
author:   William M. Mongan
language: en
narrator: US English Male

comment: Render with https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-pca-practice.md

import: https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md

link:   https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-4
        https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap

-->

# Principal Component Analysis: Practice and Going Further

This deck goes with the in-class [PCA](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-pca.md) slides. Work through it after class, at your own pace: the notebook, a step-by-step SVD, the Iris classification pipeline with its metrics, and the exercises. Attempt them before the PCA assignment.

---

## Open Colab: PCA

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/PCA_From_Scratch_and_Sklearn.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-pca-from-scratch-and-sklearn-1): [cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-pca-from-scratch-and-sklearn-1) [cell 3](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-pca-from-scratch-and-sklearn-3) [cell 4](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-pca-from-scratch-and-sklearn-4) [cell 6](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-pca-from-scratch-and-sklearn-6) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-pca-from-scratch-and-sklearn-8) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-pca-from-scratch-and-sklearn-9) [cell 10](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-pca-from-scratch-and-sklearn-10) <!-- code-viz link -->

---

---

## SVD Step-by-Step on the Same Example

Let’s compute the **SVD of the centered data matrix** $\tilde{X}$ from above.

$$
\tilde{X} =
\begin{bmatrix}
1 & -1 \\
-1 & 1 \\
0 & 0
\end{bmatrix}.
$$

#### Step 1. Compute $\tilde{X}^T \tilde{X}$ and $\tilde{X}\tilde{X}^T$

$$
\tilde{X}^T\tilde{X} =
\begin{bmatrix}
2 & -2 \\
-2 & 2
\end{bmatrix}, \quad
\tilde{X}\tilde{X}^T =
\begin{bmatrix}
2 & -2 & 0 \\
-2 & 2 & 0 \\
0 & 0 & 0
\end{bmatrix}.
$$

Both have eigenvalues $\lambda_1 = 4, \lambda_2 = 0$.

#### Step 2. Compute singular values

$$
\sigma_i = \sqrt{\lambda_i}.
$$
So $\Sigma = \mathrm{diag}(2, 0)$.

#### Step 3. Compute V and U

Right singular vectors $V$ are the eigenvectors of $\tilde{X}^T\tilde{X}$:

$$
V = \frac{1}{\sqrt{2}}
\begin{bmatrix}
1 & 1 \\
-1 & 1
\end{bmatrix}.
$$

Left singular vectors $U$ are given by:

$$
U = \tilde{X} V \Sigma^{-1}.
$$

Using only the first component (since second singular value = 0):

$$
U_1 = \frac{1}{2} \tilde{X} v_1 = \frac{1}{2}
\begin{bmatrix}
1 & -1 \\
-1 & 1 \\
0 & 0
\end{bmatrix}
\frac{1}{\sqrt{2}}
\begin{bmatrix}
1 \\
-1
\end{bmatrix}
= \frac{1}{\sqrt{2}}
\begin{bmatrix}
1 \\
-1 \\
0
\end{bmatrix}.
$$

#### Step 4. Verify reconstruction

$$
\tilde{X} = U \Sigma V^T =
\frac{1}{\sqrt{2}}
\begin{bmatrix}
1 \\
-1 \\
0
\end{bmatrix}
[2, 0]
\frac{1}{\sqrt{2}}
\begin{bmatrix}
1 & -1 \\
1 & 1
\end{bmatrix}
=
\begin{bmatrix}
1 & -1 \\
-1 & 1 \\
0 & 0
\end{bmatrix}.
$$

Perfect reconstruction!

---

## Worked Example: Two Directions of Variance

Now use six centered points:

$$
\tilde{X} =
\begin{bmatrix}
2 & 0 \\
0 & 2 \\
1 & 1 \\
-1 & -1 \\
-2 & 0 \\
0 & -2
\end{bmatrix}
$$

With $n-1 = 5$,

$$
C = \frac{1}{5}\tilde{X}^\top\tilde{X} =
\begin{bmatrix}
2 & 0.4 \\
0.4 & 2
\end{bmatrix}
\Rightarrow
\lambda_1 = 2.4,\ \lambda_2 = 1.6,\
v_1 = \tfrac{(1, 1)}{\sqrt{2}},\ v_2 = \tfrac{(1, -1)}{\sqrt{2}}.
$$

PC1 is the diagonal, with more variance. PC2 is the anti-diagonal, with less. PCA *rotates* the axes to match. Check $C_{11}$ by adding the squares of the first column and dividing by 5.

---

## Lagrange Multiplier Derivation

We maximize $w^\top C w$ subject to $\|w\|=1$. Set up

$$
\mathcal{L}(w,\alpha)=w^\top C w-\alpha(w^\top w-1).
$$

Setting the gradient to zero gives

$$
\nabla_w\mathcal{L}=2Cw-2\alpha w=0 \Rightarrow Cw=\alpha w.
$$

So $w$ must be an **eigenvector** of $C$, and the multiplier $\alpha$ is the eigenvalue, the variance along $w$. The largest eigenvalue gives PC1. Each next PC is the next eigenvector, orthogonal to the earlier ones.

---

---

## Eckart-Young Theorem Detailed

The theorem states: among all rank-$k$ matrices, $\hat{X} = U_k\Sigma_k V_k^T$ best approximates $\tilde{X}$ in Frobenius norm.

**Example:**

Let
$$
\tilde{X} = U\Sigma V^T,\ \Sigma = \text{diag}(5, 2, 1).
$$
Rank-1 approximation uses $U_1\Sigma_1 V_1^T = 5 u_1 v_1^T$.  
This captures the largest variance direction only, minimizing reconstruction error.

**Intuition:** PCA truncates small singular values, keeping dominant structure and discarding noise.

---

---

## Whitening and Scree Plot Deep Dive

**Whitening** makes features uncorrelated and with unit variance by scaling PCs:

$$
Z_{\text{white}} = Z \Lambda^{-1/2}.
$$

- Covariance of whitened features ≈ identity.
- Useful for algorithms assuming spherical distributions (e.g., ICA).

**Example:**
If eigenvalues $[4, 1]$, then dividing by their square roots scales the axes so both have unit variance.

**Scree Plot:** plot eigenvalues vs component index.  
Look for the “elbow” - where added components provide diminishing returns.

---

---

## Iris Classification Pipeline: Metrics & Validation

### OVR Linear Regression - Concept, Math, and Code

**OVR (One-vs-Rest) strategy:** Turn a $K$-class problem into $K$ binary regressions.  
For class $k$, define a target $y^{(k)}\in\{0,1\}$ (1 if sample is class $k$). Fit linear regression:
$$
\min_{w_k,b_k}\ \|y^{(k)} - (X w_k + b_k)\|_2^2.
$$
Prediction uses **scores** $s_k(x)=x^\top w_k+b_k$, choose $\hat{y}=\arg\max_k s_k(x)$.

**Pros:** Simple, interpretable, continuous scores (for ROC).  
**Cons:** Not probabilistic; can produce scores outside $[0,1]$; less robust than logistic loss.

**Code (excerpt):**

```python
class OVRLinearRegression:
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.regressors_ = []
        for c in self.classes_:
            r = LinearRegression()
            r.fit(X, (y == c).astype(float))
            self.regressors_.append(r)
        return self

    def decision_function(self, X):
        return np.column_stack([r.predict(X) for r in self.regressors_])

    def predict(self, X):
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def score_individual_r2(self, X, y):
        r2s = []
        for c, r in zip(self.classes_, self.regressors_):
            y_bin = (y == c).astype(float)
            r2s.append(r2_score(y_bin, r.predict(X)))
        return r2s, float(np.mean(r2s))
```

**Reading coefficients:** Each $w_k$ is a **normal vector** to a separating hyperplane for class $k$ vs rest. The **decision boundary** between classes $i$ and $j$ occurs where $s_i(x)=s_j(x)$.

**Regularization (optional):** Ridge regression often improves stability:
$\min \|y-Xw\|^2+\alpha\|w\|^2$. Try `Ridge()` in place of `LinearRegression()`.

---

### OVR Linear Regression Scores Intuition

Each regression computes a **continuous score** for one class vs all others.  
At prediction time, we choose the class whose regressor output is highest.

This means we are effectively computing **K regression models**, each outputting a scalar value.  
The prediction rule $\arg\max_k s_k(x)$ selects the regression whose line best “fits” the input as belonging to class $k$.

So, yes - each regression is trying to match a **one-hot** target vector, but the continuous output tells us *how close* the sample is to belonging to that class.

---

### Pipelines - Scaling & PCA

- **Baseline:** `StandardScaler → OVR Linear Regression`  
- **With PCA:** `StandardScaler → PCA(2) → OVR Linear Regression`

**Why scale first?** PCA is not scale-invariant; features with large units would dominate otherwise.

**Why PCA here?** Reduce redundancy, potentially denoise, and visualize in 2D.

### Metrics - Definitions with Formulas

- **Confusion Matrix** $[n_{ij}]$: true $i$, predicted $j$.
- **Per-class Precision/Recall/F1:**
  $$
  \text{Precision}_k=\frac{\text{TP}_k}{\text{TP}_k+\text{FP}_k},\quad
  \text{Recall}_k=\frac{\text{TP}_k}{\text{TP}_k+\text{FN}_k},\quad
  \text{F1}_k=\frac{2\cdot\text{Precision}_k\cdot\text{Recall}_k}{\text{Precision}_k+\text{Recall}_k}.
  $$
- **Macro / Weighted averages** (equal classes vs support-weighted).  
- **ROC AUC (OvR, macro):** AUC per class from continuous scores, averaged.  
- **$R^2$ (macro):** OVR regressions’ $R^2$ averaged across classes:
  $$
  R^2_k=1-\frac{\sum_i (y^{(k)}_i-\hat{y}^{(k)}_i)^2}{\sum_i (y^{(k)}_i-\bar{y}^{(k)})^2},\quad
  R^2_\text{macro}=\tfrac{1}{K}\sum_k R^2_k.
  $$

**Interpreting gaps:**
- Train $\gg$ Test → overfitting.  
- Macro $\ll$ Weighted → some minority classes perform worse.  
- High ROC AUC but lower F1 → rank quality is good, but thresholded decisions (argmax) still err; consider calibration.

---

### Macro vs Weighted Averaging

When we evaluate multiclass models, we compute metrics like **precision**, **recall**, and **F1** per class.  
But how we **average** across those classes matters - a *lot*.

---

#### Why averaging matters

Imagine a dataset with **class imbalance**:

| Class | # Samples |
|--------|------------|
| Setosa | 50 |
| Versicolor | 50 |
| Virginica | 1000 |

If our model performs very well on the dominant class (Virginica) but poorly on the small ones,  
the overall “average F1” can look *artificially high* if we weight by class size.

That’s where **macro** and **weighted** averaging come in.

---

#### Macro Average (Unweighted)

**Definition:**
Each class contributes **equally**, regardless of its frequency.

$$
\text{Macro-F1} = \frac{1}{K}\sum_{k=1}^{K} \text{F1}_k
$$

**Interpretation:**

- Treats all classes as equally important.
- Reflects *balanced* performance.
- Sensitive to small-class performance.

Yes Good when you care about fairness or minority class quality.  
No May underrepresent dominant classes if you truly care about aggregate performance.

---

#### Weighted Average (Support-Weighted)

**Definition:**
Each class’s contribution is proportional to its **support** (number of true samples $n_k$):

$$
\text{Weighted-F1} = \sum_{k=1}^{K} \frac{n_k}{\sum_j n_j} \text{F1}_k
$$

**Interpretation:**

- Heavily influenced by large classes.
- Reflects “global” dataset performance.

Yes Good when overall accuracy matters.  
No Can mask poor performance on rare classes.

---

#### Intuition Summary

| Metric Type | Weights by | Emphasizes | Good for |
|--------------|-------------|-------------|-----------|
| **Macro** | Equal across classes | Minority classes | Balanced performance, fairness |
| **Weighted** | Class frequency | Major classes | Overall performance, skewed data |

---

#### Quick Example

| Class | Support ($n_k$) | F1$_k$ |
|--------|------------------|--------|
| Setosa | 50 | 0.95 |
| Versicolor | 50 | 0.90 |
| Virginica | 1000 | 0.50 |

Compute:

**Macro F1:**
$$
\frac{0.95 + 0.90 + 0.50}{3} = 0.78
$$

**Weighted F1:**
$$
\frac{50(0.95) + 50(0.90) + 1000(0.50)}{1100} = 0.54
$$

→ Weighted average drops sharply because the dominant class (Virginica) has low F1.

---

#### Code Snippet: Computing Macro vs Weighted

```python
from sklearn.metrics import precision_recall_fscore_support

prec, rec, f1, support = precision_recall_fscore_support(y_true, y_pred)
macro_f1 = f1.mean()                           # Macro
weighted_f1 = (f1 * support).sum() / support.sum()  # Weighted

print(f"Macro F1: {macro_f1:.3f}, Weighted F1: {weighted_f1:.3f}")
```

#### Practical Guidelines

| **Situation** | **Use Macro** | **Use Weighted** |
|----------------|---------------|------------------|
| Class imbalance present | Yes | (can hide poor minor class perf.) |
| Balanced dataset | Yes (similar to weighted) | Yes |
| You care about fairness | Yes | No |
| You care about total accuracy | No | Yes |

---

#### Visual Comparison

Plot F1$_k$ for each class, plus macro and weighted averages:

```python
import matplotlib.pyplot as plt

classes = ["Setosa", "Versicolor", "Virginica"]
plt.bar(classes, f1, label="Per-class F1")
plt.axhline(macro_f1, color="red", linestyle="--", label="Macro F1")
plt.axhline(weighted_f1, color="green", linestyle="--", label="Weighted F1")
plt.legend()
plt.ylabel("F1 Score")
plt.title("Macro vs Weighted F1 Comparison")
plt.show()
```

You’ll clearly see how **weighted F1** tracks majority-class performance,  
while **macro F1** tracks average-class balance.

---

#### Key Takeaways

- **Macro average** = “How good am I *on average* across classes?”  
- **Weighted average** = “How good am I *overall*, considering class frequency?”  
- Always report **both** when datasets are **imbalanced**.  
- Combine with the **confusion matrix** for detailed class-level insight.  

---

---

## Stratified Cross-Validation Without Leakage

- **StratifiedKFold** preserves class ratios in each fold.  
- Fit `StandardScaler` and `PCA` **inside** each fold on the **training** split only.  
- Report mean ± std across folds for each metric (No PCA vs PCA).

**Why it matters:** Reduces variance in estimates and prevents optimistic bias from leakage.

---

---

## Decision Regions & Intuition

Train in PCA(2) space and plot decision regions (color-coded).  
**Simpler, smoother** regions suggest PCA found directions that align with class structure.  
If boundaries are jagged or tangled, consider more PCs or supervised reductions (LDA).

---

---

## Exercises

1. On Iris, vary `n_components` = 1, 2, 3 and compare metrics and Fisher scores.
2. Replace OVR Linear Regression with `LogisticRegression` or `Ridge` and compare ROC AUC and F1.
3. Plot **per-class ROC curves** from the decision scores.
4. Try PCA on a higher-dimensional dataset (Wine, Digits) and examine EVR and Fisher alignment.
5. Explore **whitening** and observe effects on classifiers.
6. Compute **loadings** and interpret which original features dominate PC1/PC2.
7. Implement **power iteration** to approximate PC1 and compare to SVD results.

---
