# Model Evaluation for Linear & Logistic Regression (scikit-learn)
<!--
author:   William M. Mongan
language: en
narrator: US English Male

comment: Render with https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-perceptronsmodelevaluation.md

import: https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md

link:   https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-4
        https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap

-->

# Model Evaluation for Linear & Logistic Regression (scikit-learn)

A model that scores well on the data it trained on may still fail on new data. Today we measure how well a model generalizes, using held-out data, cross-validation and the standard metrics, and then apply the same ideas to support vector machines.

**By the end of today you can:**

- Split data and use K-fold cross-validation, and say why one split is not enough
- Recognize overfitting from a gap between training and test scores
- Compute and explain RMSE and $R^2$ for regression
- Read a confusion matrix, and compute precision, recall, F1 and AUC
- Choose a decision threshold for a given cost of mistakes
- Explain what C and gamma do in an SVM and tune them with cross-validation

<details><summary>Speaker notes</summary>

Almost every project in this course ends with the question "is it any good?" Today is how you answer it honestly. The code uses only built-in or synthetic data, so nothing needs an internet connection beyond the notebook itself. Run the setup cell first, because every later cell uses it.

</details>

## Setup

<!-- run: id=cs477-liascript-perceptronsmodelevaluation-1 viz=plain -->
```python
# Core
import math
import numpy as np
import matplotlib.pyplot as plt

# scikit-learn
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    mean_squared_error, r2_score,
    precision_recall_fscore_support, classification_report,
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc, RocCurveDisplay
)
from sklearn.datasets import make_regression, load_breast_cancer

np.random.seed(42)
plt.rcParams['figure.figsize'] = (6,4)
plt.rcParams['axes.grid'] = True

print('Environment ready.')
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-perceptronsmodelevaluation-1) <!-- code-viz link -->

**Do:** Run the cell. It imports everything we use and fixes the random seed.

<details><summary>Speaker notes</summary>

Nothing to predict here. The seed keeps our numbers the same on every machine, so when your answer differs from your neighbor's, the difference is real.

</details>

## Train/Test Split

Estimate generalization by holding out data the model has **never** seen. If you evaluate on the training data, you will overestimate performance.

<!-- run: id=cs477-liascript-perceptronsmodelevaluation-2 viz=env setup=cs477-liascript-perceptronsmodelevaluation-1 -->
```python
# Synthetic regression data
X, y = make_regression(n_samples=600, n_features=5, noise=15.0, random_state=0)

# 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Simple pipeline: scale → linear regression
reg = Pipeline([('scaler', StandardScaler()), ('linreg', LinearRegression())])
reg.fit(X_train, y_train)

y_pred = reg.predict(X_test)
rmse = math.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)
print(f'Test RMSE: {rmse:.3f}, Test R^2: {r2:.3f}')
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-perceptronsmodelevaluation-2) <!-- code-viz link -->

**Discuss:** Why scale the data inside a `Pipeline` instead of scaling before the split?

**Do:** Change `test_size` to `0.5` and rerun. Which number moves, and which barely moves?

<details><summary>Speaker notes</summary>

Have teams predict which numbers will move before they rerun, and write the prediction down. After the run, ask them to explain the Discuss in terms of what the scaler is allowed to see. Listen for students who describe the result without giving a reason. Name the word leakage only after teams have tried to describe the problem themselves.

</details>

## K-Fold Cross-Validation

One split is noisy. Instead, split the data into $K$ folds. For each fold, train on the other $K-1$ and test on that fold. Report the mean and standard deviation.

<!-- run: id=cs477-liascript-perceptronsmodelevaluation-3 viz=env setup=cs477-liascript-perceptronsmodelevaluation-1,cs477-liascript-perceptronsmodelevaluation-2 -->
```python
kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores_r2   = cross_val_score(reg, X, y, cv=kf, scoring='r2')
scores_rmse = -cross_val_score(reg, X, y, cv=kf, scoring='neg_root_mean_squared_error')

print('CV R^2 (5-fold):   ', f'{scores_r2.mean():.3f} ± {scores_r2.std():.3f}')
print('CV RMSE (5-fold):  ', f'{scores_rmse.mean():.3f} ± {scores_rmse.std():.3f}')
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-perceptronsmodelevaluation-3) <!-- code-viz link -->

For classification, use `StratifiedKFold` so each fold keeps the label proportions.

**Discuss:** What does a large standard deviation across folds tell you?

**Do:** Try `n_splits=3` and `n_splits=10`. How do the mean and the spread change?

<details><summary>Speaker notes</summary>

Ask teams to record mean and spread for each setting side by side before they interpret. Circulate and check that they are comparing like with like. Listen for students who read the spread as a sign of a bad model without saying what varies between folds. Ask for the trade-off in words, not just numbers.

</details>

## Overfitting and Generalization

**Overfitting:** the model learns the noise in the training data. You see high training performance and low test or CV performance. It is usually caused by too much capacity, or by leakage.

- **High variance:** fits training data very well, changes a lot across splits.
- **High bias:** underfits, so both training and test errors are high.
- **Detect it** by comparing train and test/CV metrics.
- **Reduce it** with regularization, fewer features or more data. Tune hyperparameters with CV, never on the test set.

[![Machine Learning Fundamentals: Bias and Variance (StatQuest)](https://img.youtube.com/vi/EuBBz3bI-aA/0.jpg)](https://www.youtube.com/watch?v=EuBBz3bI-aA)

*Video summary (text equivalent):* StatQuest illustrates bias (a model too rigid to capture the true pattern) and variance (a model that changes wildly across training sets) with a simple curve-fitting example, and shows why the best test-set performance lives at the sweet spot between the two.

**Discuss:** Your training accuracy is 99% and your test accuracy is 71%. What do you suspect, and what would you try first?

**Do:** Write the three numbers you would print to diagnose a model, in the order you would print them.

<details><summary>Speaker notes</summary>

Give teams a minute to write their suspicion and first step before you take answers. For the Do, have them list three numbers in order and compare lists across teams. Common mistake: listing the test score as part of the diagnosis. Ask teams to justify the order they chose.

</details>

## Regression Metrics: RMSE and $R^2$

**RMSE** is the typical size of an error, in the same units as $y$:

$$
\text{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^n (\hat y_i - y_i)^2}.
$$

**$R^2$** is the fraction of variance explained:

$$
R^2 = 1 - \frac{\sum_i (y_i - \hat y_i)^2}{\sum_i (y_i - \bar y)^2}.
$$

$R^2 \le 1$. A value of 1 is perfect, 0 means no better than predicting the mean $\bar y$, and a negative value is worse than predicting the mean. For simple linear regression with an intercept, $R^2 = \mathrm{corr}(y,\hat y)^2$.

**Discuss:** A model has $R^2 = 0.9$ but an RMSE of 500 dollars on house prices. Is it good?

**Do:** Using the output from the split slide, say in one sentence what the RMSE means for this data.

<details><summary>Speaker notes</summary>

Have teams discuss before you comment, and ask them to say which number they would trust for what purpose. For the Do, collect a few one-sentence meanings of RMSE and check that each includes the units of the data. Listen for students who treat R squared alone as a verdict.

</details>

## Classification: A Logistic Regression Model

Now a binary problem: the breast cancer dataset, where 0 is malignant and 1 is benign.

<!-- run: id=cs477-liascript-perceptronsmodelevaluation-4 viz=env setup=cs477-liascript-perceptronsmodelevaluation-1 -->
```python
data = load_breast_cancer()
X_clf = data.data
y_clf = data.target  # 0 = malignant, 1 = benign

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X_clf, y_clf, test_size=0.25, random_state=42, stratify=y_clf
)

clf = Pipeline([('scaler', StandardScaler()),
                ('logreg', LogisticRegression(max_iter=1000))])
clf.fit(Xc_train, yc_train)

y_pred = clf.predict(Xc_test)        # hard labels at threshold 0.5
y_prob = clf.predict_proba(Xc_test)[:, 1]  # P(y=1|x)
print(classification_report(yc_test, y_pred, target_names=data.target_names))
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-perceptronsmodelevaluation-4) <!-- code-viz link -->

**Discuss:** Accuracy looks high here. Why might accuracy alone mislead on a different dataset?

**Do:** Find the row for each class in the report and circle its recall.

<details><summary>Speaker notes</summary>

Give teams time to look at the report and answer the Discuss before you comment. Ask them to invent a dataset where the same report would be misleading. For the Do, check that each team finds the right row and column before moving on. Keep the report on screen, because the next slides explain each column.

</details>

## Confusion Matrix

Counts of correct and incorrect predictions at one threshold (0.5 by default). Let the positive class be **benign** ($y=1$):

- **TP:** predicted 1, true 1
- **FP:** predicted 1, true 0
- **TN:** predicted 0, true 0
- **FN:** predicted 0, true 1

<!-- run: id=cs477-liascript-perceptronsmodelevaluation-5 viz=plain setup=cs477-liascript-perceptronsmodelevaluation-1,cs477-liascript-perceptronsmodelevaluation-4 -->
```python
cm = confusion_matrix(yc_test, y_pred, labels=[0,1])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['malignant','benign'])
disp.plot()
plt.title('Confusion Matrix')
plt.show()
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-perceptronsmodelevaluation-5) <!-- code-viz link -->

**Discuss:** Which cell is the most costly mistake for a cancer screen: FP or FN? Why?

**Do:** Label the four cells of the plot with TP, FP, TN and FN.

<details><summary>Speaker notes</summary>

Have teams label the cells and name the positive class aloud before discussing cost. Then ask them to choose a costly cell for a cancer screen and defend the choice. Listen for students who pick a cell without checking which class is positive. Insist that every answer state the positive class first.

</details>

## Precision, Recall and F1

- **Precision:** of the cases we called positive, how many were right? $\text{Precision}=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}}$
- **Recall** (sensitivity): of the actual positives, how many did we find? $\text{Recall}=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}$
- **F1:** the harmonic mean, which balances the two. $\text{F1} = 2 \cdot \frac{\text{Precision}\cdot \text{Recall}}{\text{Precision}+\text{Recall}}$

```python
prec, rec, f1, _ = precision_recall_fscore_support(yc_test, y_pred, average='binary')
print(f'Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}')
```

With imbalanced classes, accuracy can mislead. Prefer precision, recall, F1 and AUC.

**Discuss:** A spam filter marks a real message as spam. Which of the two metrics did that hurt?

**Do:** Compute precision and recall by hand from your confusion matrix, then check them against the code.

<details><summary>Speaker notes</summary>

Have teams work the Discuss before you explain any metric. Ask them to say which sentence in the definitions supports their answer. For the Do, circulate and check their counts against the matrix before they run the code. Listen for students who divide by the wrong total.

</details>

## ROC Curve and AUC

The **ROC curve** plots recall (true positive rate) against false positive rate as you vary the threshold on $p=\Pr(y=1\mid x)$. **AUC** is the area under it, and equals the probability that a randomly chosen positive ranks above a randomly chosen negative.

<!-- run: id=cs477-liascript-perceptronsmodelevaluation-6 viz=plain setup=cs477-liascript-perceptronsmodelevaluation-1,cs477-liascript-perceptronsmodelevaluation-4 -->
```python
fpr, tpr, thr = roc_curve(yc_test, y_prob)
roc_auc = auc(fpr, tpr)

RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=roc_auc, estimator_name='LogisticRegression').plot()
plt.title(f'ROC Curve (AUC = {roc_auc:.3f})')
plt.show()
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-perceptronsmodelevaluation-6) <!-- code-viz link -->

AUC does not depend on one threshold, it is more robust to class imbalance than accuracy, and it measures how well the scores rank the cases.

**Discuss:** What would the ROC curve look like for a model that guesses at random? For a perfect model?

**Do:** Sketch both curves next to the real one, and write down their AUC values.

<details><summary>Speaker notes</summary>

Give teams a minute to sketch before anyone speaks, and compare sketches across teams. Ask students to explain the shape in terms of the true and false positive rates. Check that their AUC values match their sketches. Common mistake: drawing the perfect curve as a straight line from corner to corner.

</details>

## Cross-Validation for Classification

<!-- run: id=cs477-liascript-perceptronsmodelevaluation-7 viz=env setup=cs477-liascript-perceptronsmodelevaluation-1,cs477-liascript-perceptronsmodelevaluation-4 -->
```python
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# AUC via cross_val_score (uses predict_proba by default for 'roc_auc')
auc_cv = cross_val_score(clf, X_clf, y_clf, cv=skf, scoring='roc_auc')
f1_cv  = cross_val_score(clf, X_clf, y_clf, cv=skf, scoring='f1')

print('CV AUC (5-fold): ', f'{auc_cv.mean():.3f} ± {auc_cv.std():.3f}')
print('CV F1  (5-fold): ', f'{f1_cv.mean():.3f} ± {f1_cv.std():.3f}')
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-perceptronsmodelevaluation-7) <!-- code-viz link -->

**Discuss:** Why report AUC and F1 together here?

**Do:** Compare the spread of the two metrics. Which is steadier across folds?

<details><summary>Speaker notes</summary>

Ask teams to state, before they compare numbers, what question each metric answers. For the Do, have them compare spreads and justify which is steadier. Listen for students who treat the metrics as interchangeable. Ask what they would do if the two disagreed.

</details>

## Choosing a Threshold

Moving the threshold trades precision for recall.

<!-- run: id=cs477-liascript-perceptronsmodelevaluation-8 viz=plain setup=cs477-liascript-perceptronsmodelevaluation-1,cs477-liascript-perceptronsmodelevaluation-4 -->
```python
# Sweep thresholds and compute precision/recall pairs
thresholds = np.linspace(0.0, 1.0, 21)
pairs = []
for thr in thresholds:
    y_hat = (y_prob >= thr).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(yc_test, y_hat, average='binary', zero_division=0)
    pairs.append((thr, p, r, f1))

for thr, p, r, f1 in pairs[:5]:
    print(f't={thr:.2f}: Precision={p:.3f}, Recall={r:.3f}, F1={f1:.3f}')

# Simple PR visualization
pr = np.array(pairs)
plt.plot(pr[:,1], pr[:,2], marker='o')  # Recall (x) vs Precision (y)
plt.xlabel('Precision'); plt.ylabel('Recall'); plt.title('Precision–Recall tradeoff (varying threshold)')
plt.show()
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-perceptronsmodelevaluation-8) <!-- code-viz link -->

In safety-critical tasks such as medical screening, prefer **high recall** (few false negatives) even if precision drops. In spam filtering, you may prefer **precision**.

**Discuss:** Name a task where you would raise the threshold, and one where you would lower it.

**Do:** Find a threshold where recall is at least 0.98, and report the precision you pay for it.

<details><summary>Speaker notes</summary>

Let teams argue their examples before you comment. For the Do, check that each team reports both the threshold and the precision it costs. The code prints only the first few rows, so remind them to print more. Accept any task with a reason tied to the cost of each mistake.

</details>

## Pitfalls Checklist

| Task | Typical metric | scikit-learn |
|---|---|---|
| Linear regression | RMSE, $R^2$ | `mean_squared_error`, `r2_score` |
| Binary classification | Precision, recall, F1 | `precision_recall_fscore_support`, `classification_report` |
| Threshold-free ranking | ROC AUC | `roc_curve`, `auc`, `RocCurveDisplay` |
| Model selection | CV mean and std | `KFold`, `StratifiedKFold`, `cross_val_score` |
| Diagnostics | Confusion matrix | `confusion_matrix`, `ConfusionMatrixDisplay` |

- **Leakage:** fit scalers and transformers on training data only (use `Pipeline`).
- **One split is noisy:** prefer K-fold CV for model selection.
- **Imbalance:** do not rely on accuracy. Use AUC, F1 or `class_weight='balanced'`.
- **Final test:** choose hyperparameters with CV, then evaluate **once** on the held-out test set.

**Do:** Pick two of these and write a one-line example of each mistake in a project you have done.

<details><summary>Speaker notes</summary>

If you remember one line from today, make it the last one. The test set is a single-use measurement. Once you tune against it, it stops telling you the truth.

</details>

## Support Vector Machines: The Idea

An SVM learns a **max-margin** boundary. With labels $y_i \in \{-1, +1\}$ the classifier is $\mathrm{sign}(\mathbf{w}^\top \mathbf{x} + b)$, the same decision rule as logistic regression. What differs is the training objective.

- Logistic regression fits all points, so far-away points can still pull the line.
- An SVM chooses the line using only the points nearest the boundary (the **support vectors**) and makes the margin as wide as possible.
- Logistic loss decays smoothly and never reaches zero. **Hinge loss** is exactly zero beyond the margin, which is why distant points cannot move an SVM.

Warm-up: rerun [the linear and logistic regression demo](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/linear_logistic_regression_demo.ipynb) and add noise to its data. Predict which model's boundary moves more.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/linear_logistic_regression_demo.ipynb)

**Discuss:** On cleanly separated data, would you expect the two boundaries to differ? On noisy, overlapping data?

**Do:** Draw two classes of points and a boundary. Circle the points that an SVM would use.

<details><summary>Speaker notes</summary>

Have teams predict before they discuss, and write it down. Circulate while they draw their boundaries and ask which points they circled and why. Listen for students who circle points far from the boundary. For the warm-up, check that each team states a prediction before running.

</details>

## Hard and Soft Margins

**Hard margin** (separable data):

$$
\min_{\mathbf{w}, b} \ \frac{1}{2}\lVert \mathbf{w} \rVert^2
\quad \text{s.t.} \quad y_i\,(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1 \ \forall i.
$$

**Soft margin**, with slack $\xi_i \ge 0$ and penalty $C>0$:

$$
\min_{\mathbf{w}, b, \{\xi_i\}} \ \frac{1}{2}\lVert \mathbf{w} \rVert^2 + C \sum_{i=1}^n \xi_i
\quad \text{s.t.} \quad y_i\,(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1 - \xi_i.
$$

Equivalently, minimize the regularized hinge loss:

$$
\min_{\mathbf{w}, b}\ \frac{1}{2}\lVert \mathbf{w} \rVert^2 + C\sum_{i=1}^n \max\!\big(0,\,1 - y_i(\mathbf{w}^\top \mathbf{x}_i + b)\big).
$$

- Larger $C$: less regularization, so the model fits training errors more aggressively.
- Smaller $C$: more regularization, so a wider margin that tolerates more violations.

**Discuss:** What does the hinge loss charge a point that is correctly classified and beyond the margin?

**Do:** Predict whether a very large $C$ moves a model toward overfitting or underfitting.

<details><summary>Speaker notes</summary>

Have teams answer the hinge-loss question from the formula on the slide before you comment. For the Do, ask each team to commit to a direction and give a reason in terms of how much the model is penalized. Listen for students who guess without connecting C to the penalty. Come back to this when they tune C later.

</details>

## Kernels

The dual form of the SVM uses only inner products $\mathbf{x}_i^\top \mathbf{x}_j$. Swap them for a **kernel** $K(\mathbf{x}_i,\mathbf{x}_j)$ and the SVM works in a high-dimensional feature space without ever building it.

- **RBF (Gaussian):** $K(\mathbf{x},\mathbf{x}') = \exp(-\gamma \lVert \mathbf{x} - \mathbf{x}' \rVert^2)$. Larger $\gamma$ gives narrower kernels and more complex boundaries. Smaller $\gamma$ gives smoother ones.
- **Polynomial:** $K(\mathbf{x},\mathbf{x}') = (\mathbf{x}^\top \mathbf{x}' + c)^d$.

Support vectors are the training points with nonzero dual weights, and they define the boundary.

**Discuss:** Why can a linear SVM not separate two concentric circles, and what must a kernel do?

**Do:** Predict which of linear and RBF will score a higher AUC on the circles data in the next cell.

<details><summary>Speaker notes</summary>

Give teams a few minutes to sketch the circles before they discuss. Ask them what the kernel must do and to say it in their own words. For the Do, have each team commit to a prediction in writing before the next cell runs. Compare predictions with the results afterward.

</details>

## Linear vs. RBF in scikit-learn

<!-- run: id=cs477-liascript-perceptronsmodelevaluation-9 viz=plain -->
```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc
)

X, y = make_circles(n_samples=800, factor=0.4, noise=0.25, random_state=42)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

# Linear SVM (hinge) with feature scaling
lin_clf = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", LinearSVC(C=1.0, max_iter=5000))
])

# RBF SVM with probability estimates for ROC
rbf_clf = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(C=1.0, gamma="scale", kernel="rbf", probability=True))
])

lin_clf.fit(Xtr, ytr)
rbf_clf.fit(Xtr, ytr)

print("=== Linear SVM Report ===")
print(classification_report(yte, lin_clf.predict(Xte)))
print("=== RBF SVM Report ===")
print(classification_report(yte, rbf_clf.predict(Xte)))

# Confusion matrix (RBF)
cm = confusion_matrix(yte, rbf_clf.predict(Xte))
ConfusionMatrixDisplay(cm, display_labels=["class 0","class 1"]).plot()
plt.title("RBF SVM — Confusion Matrix")
plt.show()

# ROC AUC (RBF; use predict_proba for scores)
y_score = rbf_clf.predict_proba(Xte)[:,1]
fpr, tpr, thr = roc_curve(yte, y_score)
print("AUC:", auc(fpr, tpr))
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-perceptronsmodelevaluation-9) <!-- code-viz link -->

Always **scale features** for SVMs. For ROC and AUC, use `probability=True` (Platt scaling) or the `decision_function` scores.

**Discuss:** Compare the two reports. Where does the linear model go wrong?

**Do:** Open the Colab for SVM from scratch and look at the margin plot: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/SVM_From_Scratch_Linear_and_Kernel.ipynb) [cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-svm-from-scratch-linear-and-kernel-1) [cell 3](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-svm-from-scratch-linear-and-kernel-3) [cell 4](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-svm-from-scratch-linear-and-kernel-4) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-svm-from-scratch-linear-and-kernel-8) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-svm-from-scratch-linear-and-kernel-9) [cell 10](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-svm-from-scratch-linear-and-kernel-10) [cell 11](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-svm-from-scratch-linear-and-kernel-11) [cell 12](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-svm-from-scratch-linear-and-kernel-12) [cell 13](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-svm-from-scratch-linear-and-kernel-13) [cell 14](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-svm-from-scratch-linear-and-kernel-14) <!-- code-viz link -->

<details><summary>Speaker notes</summary>

Ask teams to read both reports class by class before they answer. Have them point to specific numbers that support their answer. Listen for students who report only overall accuracy. Ask why scaling matters here and take a few explanations before you offer any.

</details>

## From Scratch: Hinge-Loss SGD

A didactic linear SVM using subgradient steps on the hinge loss. It is not production quality.

<!-- run: id=cs477-liascript-perceptronsmodelevaluation-10 viz=env -->
```python
import numpy as np

def sgd_linear_svm(X, y, C=1.0, lr=1e-2, epochs=200):
    # y in {-1, +1}
    n, d = X.shape
    w = np.zeros(d); b = 0.0
    for _ in range(epochs):
        for i in np.random.permutation(n):
            margin = y[i]*(X[i].dot(w) + b)
            if margin >= 1:
                # Only regularization term
                w -= lr * w
            else:
                # Regularization + hinge penalty gradient
                w -= lr * (w - C * y[i] * X[i])
                b += lr * (C * y[i])
    return w, b

# Example on a linearly separable toy set
rng = np.random.default_rng(0)
X_pos = rng.normal(loc=[2,2], scale=0.5, size=(50,2))
X_neg = rng.normal(loc=[-2,-2], scale=0.5, size=(50,2))
X_toy = np.vstack([X_pos, X_neg])
y_toy = np.hstack([np.ones(50), -np.ones(50)])

w, b = sgd_linear_svm(X_toy, y_toy, C=1.0, lr=1e-2, epochs=20)
print("w:", w, "b:", b)
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-perceptronsmodelevaluation-10) <!-- code-viz link -->

**Discuss:** In the loop, what happens to a point with margin at least 1? Which line of the code shows it?

**Do:** Check that the printed `w` points from the negative cluster toward the positive one.

<details><summary>Speaker notes</summary>

Have teams find the line themselves before they discuss. Ask them to say what the update does for each kind of point. For the Do, check that they compare w with the cluster positions, not just print it. Listen for students who cannot connect the code to the hinge loss on the earlier slide.

</details>

## Tuning C and gamma

<!-- run: id=cs477-liascript-perceptronsmodelevaluation-11 viz=env setup=cs477-liascript-perceptronsmodelevaluation-9,cs477-liascript-perceptronsmodelevaluation-10 -->
```python
from sklearn.model_selection import GridSearchCV

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", probability=True))
])

param_grid = {
    "svm__C": [0.1, 1, 10],
    "svm__gamma": ["scale", 0.1, 0.01]
}

grid = GridSearchCV(pipe, param_grid, scoring="roc_auc",
                    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42))
grid.fit(X, y)
print("Best AUC:", grid.best_score_)
print("Best params:", grid.best_params_)
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-perceptronsmodelevaluation-11) <!-- code-viz link -->

- $C$ sets the margin-violation trade-off (regularization strength).
- $\gamma$ sets the kernel width. Too large overfits with a wiggly boundary, and too small underfits with an overly smooth one.

Use the same metrics as for logistic regression: precision, recall, F1 and AUC. For imbalanced data, prefer AUC and precision-recall curves over accuracy. Calibrate scores if you need probabilities for a downstream threshold.

**Discuss:** Why do we pick C and gamma by cross-validation instead of by the test score?

**Do:** Read off the best parameters and say which corner of the grid they sit in. If they sit on an edge, what should you try next?

<details><summary>Speaker notes</summary>

Have teams answer the Discuss with the test-set rule from earlier in mind. For the Do, ask each team to report where its best parameters sit in the grid and what they would try next. Listen for students who accept an edge result without question. Ask what they would change before rerunning.

</details>

## Practice

1. Compare 3-, 5- and 10-fold CV for $R^2$ and AUC.
2. Drop 60% of the benign samples and compare accuracy, AUC and F1.
3. Pick a threshold that achieves recall at least 0.98, and report the precision and F1 it gives.
4. Add `PolynomialFeatures` to the regression pipeline and compare CV RMSE and $R^2$ as the degree grows. Watch for overfitting.
5. For logistic regression, vary `C` over `np.logspace(-3, 2, 10)` and plot AUC against `C`.
6. Plot the decision boundaries of linear and RBF SVMs on `make_circles`, and discuss bias and variance.
7. Replace `make_circles` with `load_breast_cancer` and compare logistic regression and an RBF SVM by AUC.
8. Add an $L_1$ penalty to the from-scratch SGD and look at the sparsity of $\mathbf{w}$.

<details><summary>Speaker notes</summary>

If you only do two, do number 2 and number 3. They show you why accuracy alone is not enough, and why a threshold is a decision about costs.

</details>
