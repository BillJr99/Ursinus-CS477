<!--
author:   William M. Mongan
language: en
narrator: US English Male

comment: Render with https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression-practice-3.md

import: https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md

link:   https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-4
        https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap

-->

# Linear and Logistic Regression: Practice, Part 3

This is part 3 of 3. Go back to [Part 1: foundations and the closed-form solution](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression-practice.md) or [Part 2: regularization and binary logistic regression](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression-practice-2.md). The in-class deck is [Linear and Logistic Regression](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-regression.md).

## 12. Scikit‑learn Logistic Regression on a Real Dataset

We use the **Breast Cancer Wisconsin** dataset, which contains the following features mapped to a benign/malignant binary classification.

| # | Base Feature | Description |
|---|---------------|--------------|
| 1 | **radius** | Mean distance from the center to points on the perimeter |
| 2 | **texture** | Standard deviation of gray-scale values |
| 3 | **perimeter** | Perimeter of the cell nucleus |
| 4 | **area** | Area of the cell nucleus |
| 5 | **smoothness** | Local variation in radius lengths |
| 6 | **compactness** | $ \frac{(\text{perimeter})^2}{\text{area}} - 1.0 $ |
| 7 | **concavity** | Severity of concave portions of the contour |
| 8 | **concave points** | Number of concave portions of the contour |
| 9 | **symmetry** | Symmetry of the nucleus |
| 10 | **fractal dimension** | Coastline approximation (a measure of boundary complexity) |





---


### What this code does, line by line

- Load the Breast Cancer Wisconsin dataset into `(X, y)` with `y ∈ {0,1}`.
- Stratified `train_test_split` preserves label proportions in both splits.
- Pipeline: `StandardScaler` → `LogisticRegression(max_iter=500, C=1.0)`.
- Fit on training data; compute:
  - `y_pred` - hard labels using the default 0.5 threshold.
  - `y_prob` - predicted probability for the positive class.
- `classification_report` - precision/recall/F1 for each class and macro/weighted averages.
- `confusion_matrix` and `ConfusionMatrixDisplay` - counts of TP, FP, TN, FN (display labels set to malignant/benign).
- ROC/AUC:
  - `roc_curve(y_test, y_prob)` - sweep threshold to get `fpr`, `tpr`.
  - `auc(fpr, tpr)` - area under the ROC curve.
  - Plot ROC with title embedding the numeric AUC.

#### Mathematical step
Logistic regression with L2 regularization solves $ \min_θ \; -\sum \log p(y|x;θ) + \lambda \|θ\|_2^2 $.
AUC summarizes ranking quality independent of a specific threshold.

---

### Understanding F1 Score and Support

When evaluating a **classification model**, we often look beyond accuracy to metrics that consider the balance between correctly predicting positive and negative classes.
Two of these are the **F1 score** and **support**.

---

#### 1. The Confusion Matrix Foundation

All classification metrics are based on the **confusion matrix**, which summarizes predictions versus actual labels:

|                | **Predicted Positive** | **Predicted Negative** |
|----------------|------------------------|------------------------|
| **Actual Positive** | True Positive (TP) | False Negative (FN) |
| **Actual Negative** | False Positive (FP) | True Negative (TN) |

From this, we define:

- **Precision**: fraction of predicted positives that are truly positive
  $$
  \text{Precision} = \frac{TP}{TP + FP}
  $$

- **Recall (Sensitivity)**: fraction of actual positives that are correctly identified
  $$
  \text{Recall} = \frac{TP}{TP + FN}
  $$

---

#### 2. F1 Score

The **F1 score** is the **harmonic mean** of precision and recall.
It balances the two: high F1 means the classifier has both high precision and high recall.

$$
F_1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}
$$

**Key properties:**
- $ F_1 \in [0,1] $
- $ F_1 = 1 $ is perfect precision and recall.
- It **penalizes extreme imbalance**: if one of precision or recall is very low, $ F_1 $ drops sharply.
- Particularly useful when the dataset is **imbalanced**, i.e., one class occurs much more frequently than the other.

**Example:**
If a model identifies 80% of all true positives (recall = 0.8) and 70% of its positive predictions are correct (precision = 0.7), then
$$
F_1 = 2 \times \frac{0.7 \times 0.8}{0.7 + 0.8} = 0.746.
$$

---

#### 3. Support

The **support** for a class is simply the **number of true instances** of that class in the dataset.

$$
\text{Support(class } i\text{)} = \text{number of samples with } y = i
$$

In `sklearn.metrics.classification_report`, support tells you how many test examples there are for each class:

```
              precision    recall  f1-score   support
           0       0.91      0.89      0.90       120
           1       0.84      0.87      0.86        80
```

Here:
- Support for class 0 = 120 (there were 120 true negatives)
- Support for class 1 = 80 (there were 80 true positives)

Support isn’t a performance metric-it’s a **count**-but it’s important because it shows the **class distribution**.
If support is highly uneven, metrics like accuracy can be misleading, while the F1 score remains more informative.

---

#### 4. Summary Table

| Metric | Formula | Measures | Best Value | Notes |
|---------|----------|-----------|-------------|--------|
| **Precision** | $ TP / (TP + FP) $ | Correctness of positive predictions | 1.0 | High precision = few false alarms |
| **Recall** | $ TP / (TP + FN) $ | Coverage of actual positives | 1.0 | High recall = few missed positives |
| **F1 Score** | $ 2 \times \frac{PR}{P + R} $ | Harmonic mean of precision & recall | 1.0 | Balances false positives & false negatives |
| **Support** | Count of true instances per class | Data distribution | - | Not a score; contextual information |

---

#### 5. When to Use F1 Score

- When class distribution is **uneven** (e.g., 90% negatives, 10% positives).
- When **false positives and false negatives** have similar costs.
- When you want a **single metric** summarizing precision-recall trade-off.

---

**In short:**
> The **F1 score** balances precision and recall into one interpretable number,
> while **support** tells you how many samples there are in each true class,
> providing essential context for understanding your model’s performance.

---

### Understanding ROC and AUC in the Breast Cancer Example

When evaluating the logistic regression model on the Breast Cancer dataset, we often go beyond accuracy to understand how well the model distinguishes between the two classes - **malignant (0)** and **benign (1)**.
The **Receiver Operating Characteristic (ROC)** curve and the **Area Under the Curve (AUC)** provide a powerful, threshold-independent way to measure this.

---

#### 1. The Idea Behind ROC Curves

The logistic regression model outputs a **probability** $ \hat{p}_i = P(y_i = 1 | x_i) $ for each sample.
To make a classification, we must choose a **threshold** (typically 0.5):
- If $ \hat{p}_i \ge 0.5 $, predict class 1 (benign)
- If $ \hat{p}_i < 0.5 $, predict class 0 (malignant)

However, the choice of threshold affects **how sensitive or specific** the classifier is.

To explore performance across **all possible thresholds**, we vary the threshold $ t $ from 0 to 1 and record:

| Metric | Formula | Interpretation |
|---------|----------|----------------|
| **True Positive Rate (TPR)** | $ \frac{TP}{TP + FN} $ | Probability of correctly detecting a positive case (Recall or Sensitivity) |
| **False Positive Rate (FPR)** | $ \frac{FP}{FP + TN} $ | Probability of incorrectly labeling a negative case as positive |

By plotting **TPR** (y-axis) versus **FPR** (x-axis) for all thresholds, we get the **ROC curve**.

---

#### 2. Reading the ROC Curve

- A perfect classifier: ROC curve hugs the **top-left corner** → TPR = 1, FPR = 0.
- A random classifier: ROC curve lies along the **diagonal line** (TPR = FPR).
- The closer the ROC curve is to the top-left corner, the better the classifier separates the two classes.

---

#### 3. AUC: Area Under the ROC Curve

The **AUC (Area Under the Curve)** is a scalar summary of the ROC curve - it measures the probability that the classifier will rank a randomly chosen positive sample higher than a randomly chosen negative one.

Formally:
$$
\text{AUC} = P(\hat{p}_{\text{positive}} > \hat{p}_{\text{negative}}).
$$

**Interpretation:**

| AUC Value | Meaning |
|------------|----------|
| 1.0 | Perfect classification |
| 0.9-1.0 | Excellent discrimination |
| 0.8-0.9 | Good |
| 0.7-0.8 | Fair |
| 0.5 | No discriminative ability (random guessing) |

---

#### 4. Computing and Plotting ROC AUC in Python

You can compute and visualize the ROC and AUC as follows:

```python
from sklearn.metrics import roc_curve, roc_auc_score

# Predicted probabilities for the positive class (benign)
y_prob = pipe.predict_proba(X_test)[:, 1]

# Compute ROC curve points
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

# Compute AUC
auc = roc_auc_score(y_test, y_prob)
print(f"ROC AUC (test set): {auc:.3f}")

# Plot ROC curve
plt.figure(figsize=(6, 6))
plt.plot(fpr, tpr, color="blue", linewidth=2, label=f"ROC curve (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random guess (AUC = 0.5)")
plt.xlabel("False Positive Rate (1 - Specificity)")
plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC Curve - Logistic Regression on Breast Cancer Dataset")
plt.legend()
plt.grid(True)
plt.show()
```

---

#### 5. Interpretation for the Breast Cancer Model

You’ll typically see an **AUC around 0.98-0.99** for the logistic regression model on this dataset.
This means the classifier can correctly rank a malignant vs. benign sample about **98-99% of the time**, indicating **excellent separability** between the two classes.

- The ROC curve will rise steeply toward the top-left corner.
- The model achieves high recall (detects most malignant tumors) while keeping false positives low.

---

#### 6. Why ROC AUC is Useful

- **Threshold-independent:** Evaluates the model across *all* possible thresholds, unlike accuracy or F1, which depend on one threshold (usually 0.5).
- **Robust to class imbalance:** Works well even when classes are unequally represented (as in many medical datasets).
- **Intuitive probabilistic meaning:** Measures the model’s ability to correctly order samples by risk.

---

**In summary:**
> The ROC curve shows how sensitivity and specificity trade off as you vary the classification threshold,
> while the AUC quantifies the model’s overall ability to discriminate between malignant and benign tumors.
> In this Breast Cancer example, a high AUC (>0.98) confirms that logistic regression is an exceptionally effective linear classifier for this dataset.







---


## Code Cell
```python
# Visualizing the breast cancer dataset

# 1) Load data and split
data = load_breast_cancer()
X = data.data                  # shape (n_samples, 30)
y = data.target                # 0 = malignant, 1 = benign
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 2) Fit a well-conditioned logistic regression (scale + higher max_iter)
pipe = Pipeline([
    ("scaler", StandardScaler(with_mean=True)),
    ("logreg", LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs"))
])
pipe.fit(X_train, y_train)

# 3) Compute linear score z and probabilities on the TEST set
# For binary LogisticRegression, decision_function returns the raw logit (z = x^T theta + b).
z_test = pipe.decision_function(X_test)          # shape (n_test,)
p_test = pipe.predict_proba(X_test)[:, 1]        # P(y=1 | x)

# 4) Prepare a smooth grid in z and draw the sigmoid curve σ(z)
z_min = z_test.min()
z_max = z_test.max()
padding = 0.5 * (z_max - z_min + 1e-9)
z_grid = np.linspace(z_min - padding, z_max + padding, 400)
sigmoid = lambda z: 1.0 / (1.0 + np.exp(-z))
sig_grid = sigmoid(z_grid)

# 5) Plot: sigmoid curve; true labels at (z_i, y_i) with small jitter; predicted probs at (z_i, p_i)
plt.figure(figsize=(8, 5))

# Sigmoid model curve
plt.plot(z_grid, sig_grid, linewidth=2, label="Sigmoid model  σ(z) = 1/(1+e^{-z})")

# True labels (0/1) vs their z positions (add tiny vertical jitter for visibility)
rng = np.random.default_rng(0)
jitter = (rng.random(len(y_test)) - 0.5) * 0.04
plt.scatter(z_test, y_test + jitter, s=40, alpha=0.75, edgecolor="k",
            label="True class (0/1) at z_i", c=y_test, cmap="bwr")

# Predicted probabilities at the same z positions
plt.scatter(z_test, p_test, s=36, marker="x", color="black",
            label="Predicted probability ŷ = σ(z_i)")

plt.title("Breast Cancer (Test Set): True Labels and Predicted Probabilities vs Linear Score z")
plt.xlabel("Linear score  z = xᵀθ + b   (decision_function)")
plt.ylabel("Probability / Class")
plt.ylim(-0.1, 1.1)
plt.legend()
plt.grid(True)
plt.show()

# 6) Print the learned parameters in a readable form.
#    For a pipeline, get intercept_ and coef_ from the final estimator.
logreg = pipe.named_steps["logreg"]
scaler = pipe.named_steps["scaler"]

# --- Fix deprecation: extract scalar explicitly ---
theta0_std = logreg.intercept_.item()      # scalar intercept in standardized space
theta_std = logreg.coef_.ravel()           # shape (n_features,) in standardized space

print("Fitted logistic parameters (on STANDARDIZED features):")
print(f"  θ₀ (intercept) = {theta0_std:.6f}")
print(f"  ‖θ‖₂           = {np.linalg.norm(theta_std):.6f}")
print("  First few weights:", np.array2string(theta_std[:6], precision=4, separator=", "))

# --- Optional: convert coefficients back to ORIGINAL feature space ---
# StandardScaler: x_std = (x - mean_) / scale_
# z_std = θ₀_std + Σ_j θ_std_j * x_std_j
#      = [θ₀_std - Σ_j θ_std_j * mean_j/scale_j] + Σ_j (θ_std_j/scale_j) * x_j
# So:
theta_orig = theta_std / scaler.scale_
theta0_orig = theta0_std - np.sum(theta_std * scaler.mean_ / scaler.scale_)

print("\nFitted logistic parameters (on ORIGINAL feature scales):")
print(f"  θ₀ (intercept) = {theta0_orig:.6f}")
print(f"  ‖θ‖₂           = {np.linalg.norm(theta_orig):.6f}")
print("  First few weights:", np.array2string(theta_orig[:6], precision=4, separator=", "))

# Optional: print explicit log-odds equation using feature names (original scale)
terms_orig = [f"{theta_orig[j]:.4f}*{data.feature_names[j]}" for j in range(len(theta_orig))]
equation_orig = "log( p / (1 - p) ) = " + f"{theta0_orig:.4f} + " + " + ".join(terms_orig)
print("\nEstimated logistic model on ORIGINAL features:\n", equation_orig)
```


---


## 13. Regularization & the Role of C

`LogisticRegression` uses L2 regularization by default. The parameter **`C`** is the **inverse** of regularization strength (larger `C` → less regularization). We sweep `C` to observe its effect.





---


## Code Cell
```python

Cs = [0.01, 0.1, 1.0, 10.0, 100.0]
aucs = []

for C in Cs:
    clf = Pipeline([("scaler", StandardScaler()), ("logreg", LogisticRegression(max_iter=500, C=C))])
    clf.fit(X_train, y_train)
    y_prob = clf.predict_proba(X_test)[:,1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    aucs.append(auc(fpr, tpr))

plt.plot(Cs, aucs, marker="o")
plt.xscale("log")
plt.xlabel("C (inverse regularization strength)")
plt.ylabel("AUC on test set")
plt.title("Effect of Regularization on AUC")
plt.show()
```

---



### What this code does, line by line

- Define a grid of regularization parameters via `C ∈ {0.01, 0.1, 1, 10, 100}` (note: larger `C` ⇒ weaker regularization).
- For each `C`:
  - Refit the standardized logistic model on the same train split.
  - Compute AUC on the test split and store it.
- Plot AUC vs `C` on a log-x scale.

#### Mathematical step
`C = 1/λ`. Over-regularization (small `C`) can underfit; too little regularization (large `C`) can overfit. The curve helps choose a reasonable trade-off.





---


## 14. Multiclass Logistic Regression (Softmax) with Iris

For more than two classes, scikit‑learn uses an OvR (one‑vs‑rest) or multinomial (softmax) formulation. Here we use `multi_class='auto'`.





---


## Code Cell
```python

iris = load_iris()
X = iris.data[:, :2]  # use 2 features for visualization
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

clf = Pipeline([("scaler", StandardScaler()),
                ("logreg", LogisticRegression(max_iter=500))])
clf.fit(X_train, y_train)
acc = clf.score(X_test, y_test)
print(f"Test accuracy (Iris, 2 features): {acc:.3f}")

# Plot decision regions
xx, yy = np.meshgrid(np.linspace(X[:,0].min()-0.5, X[:,0].max()+0.5, 300),
                     np.linspace(X[:,1].min()-0.5, X[:,1].max()+0.5, 300))
grid = np.c_[xx.ravel(), yy.ravel()]
Z = clf.predict(grid).reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.5, levels=np.arange(4)-0.5)
plt.scatter(X[:,0], X[:,1], c=y, edgecolor="k")
plt.xlabel(iris.feature_names[0]); plt.ylabel(iris.feature_names[1])
plt.title("Multiclass Logistic Regression Decision Regions (Iris)")
plt.show()
```



---



### What this code does, line by line

- Load Iris and take the first two features for 2D visualization.
- Stratified train/test split.
- Pipeline: standardize → multinomial/ovr logistic regression (auto selection).
- `clf.score` reports accuracy on the test set.
- Decision regions:
  - Build a dense grid in the 2D feature plane.
  - Predict class on each grid point and reshape to the grid.
  - `contourf` to visualize predicted regions, then scatter the true points with class-colored markers.
- Axis labels use the dataset's feature names.

#### Mathematical step
Multiclass logistic regression maximizes the multinomial log-likelihood with softmax:
$ p(y=k|x) = \frac{\exp(θ_k^\top x)}{\sum_j \exp(θ_j^\top x)} $.


---



### Exercises

1. **Threshold tuning:** By default, we predict class 1 if `p >= 0.5`. Change the threshold and see how precision/recall trade off.
2. **Class imbalance:** Create an imbalanced synthetic dataset (e.g., 90% of one class). Compare AUC, accuracy, and F1. Try `class_weight='balanced'`.
3. **Regularization path:** Sweep `C` more finely, and visualize coefficients vs. `C` on the breast cancer dataset.
4. **Feature subsets:** On the breast cancer dataset, try using only a subset of features. Does performance change significantly?


---

## Regression Sums of Squares: TSS, RSS, SSR

**Total Sum of Squares (TSS).** Baseline variability of the response around its mean:  
$$
\text{TSS}=\sum_{i=1}^n (y_i-\bar y)^2.
$$

**Residual Sum of Squares (RSS).** Unexplained variability left in the residuals:  
$$
\text{RSS}=\sum_{i=1}^n (y_i-\hat y_i)^2.
$$

**Regression (Explained) Sum of Squares (SSR).** Variation explained by the fitted model:  
$$
\text{SSR}=\sum_{i=1}^n (\hat y_i-\bar y)^2.
$$

**Decomposition (with an intercept):**  
$$
\text{TSS}=\text{SSR}+\text{RSS}.
$$

**Connection to $R^2$ (with an intercept):**  
$$
R^2=\frac{\text{SSR}}{\text{TSS}}=1-\frac{\text{RSS}}{\text{TSS}}.
$$

Notes:
- The orthogonal decomposition $\text{TSS}=\text{SSR}+\text{RSS}$ holds when the model includes an intercept (so residuals sum to zero).  
- Degrees of freedom (full-rank OLS with $k$ predictors + intercept): $\operatorname{df}(\text{TSS})=n-1$, $\operatorname{df}(\text{SSR})=k$, $\operatorname{df}(\text{RSS})=n-k-1$.  
- In matrix form with $y\in\mathbb{R}^n$, hat matrix $H=X(X^\top X)^{-1}X^\top$, and $P_1=\frac{1}{n}\mathbf{1}\mathbf{1}^\top$:  
  $\text{TSS}=\|y-\bar y\mathbf{1}\|^2,\;\text{RSS}=\|(I-H)y\|^2,\;\text{SSR}=\|(H-P_1)y\|^2.$

---

## Regression Evaluation: RMSE and Coefficient of Determination ($R^2$)

**RMSE.** The root mean squared error measures the average magnitude of prediction error:
$$
\text{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^n (\hat y_i-y_i)^2}.
$$

**Coefficient of determination $R^2$.** With an intercept in the model, $R^2$ can be viewed two equivalent ways:
1. **Residual vs. total variance:**
$$
R^2 = 1 - \frac{\sum_{i=1}^n (y_i-\hat y_i)^2}{\sum_{i=1}^n (y_i-\bar y)^2}
= 1 - \frac{\text{RSS}}{\text{TSS}}.
$$

2. **Explained vs. actual variance (variance ratio):**
if the model is unbiased and includes an intercept,
$$
R^2 = \frac{\operatorname{Var}(\hat y)}{\operatorname{Var}(y)},
$$
which is the **ratio of estimated variance to actual variance**, i.e., the fraction of variance explained by the model.

Notes:
- $R^2\in(-\infty,1]$; $1$ is perfect fit; $0$ means no better than predicting $\bar y$; negative values indicate worse than the mean predictor.
- For simple linear regression with an intercept, $R^2 = \big(\mathrm{corr}(y,\hat y)\big)^2$.
- $R^2$ is not meaningful for probabilistic classification (logistic regression); use log-loss, ROC/AUC, PR, calibration instead.



---
