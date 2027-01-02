---
layout: assignment
permalink: Assignments/SupportVectorMachines
title: "Assignment: Support Vector Machines (SVM) - From Scratch and with Libraries"

info:
  points: 100
  goals:
    - Understand the geometric and optimization foundations of linear SVMs.
    - Implement a linear SVM from scratch using gradient descent and hinge loss.
    - Use scikit-learn's SVM implementation for nonlinear kernels and comparison.
    - Analyze margins, support vectors, and kernel behavior visually.
    - Solve a scaffolded applied problem creatively with SVM concepts.
  purpose: "To build SVMs from geometric intuition to working code: derive the objective, train a linear SVM by gradient descent, use kernels from scikit-learn, and apply SVMs to two new datasets."
  tilt:
    task: "Derive the SVM objective, code a linear SVM from scratch, compare kernels, classify handwritten digits, and detect faulty sensors."
    criteria: "I look for a derivation you can explain, a scratch SVM that behaves like the library, plots you refer to in words, and an honest look at margins and generalization."
  concepts:
    - Margin maximization and separating hyperplanes
    - Hinge loss and regularization
    - Kernel trick (polynomial, RBF)
    - Model complexity vs. generalization
  tasks:
    - Derive and implement linear SVM from scratch using hinge loss and gradient descent.
    - Apply scikit-learn SVMs with kernels to visualize decision boundaries.
    - Solve a new classification problem using SVMs (with scaffolding provided).
  first_draft:
    description: "A short first draft, scored 1 to 3 in each category. Submit it by its due date and use the feedback in your final draft."
    rubric:
      - description: "Linear SVM from scratch"
        one: "No SVM code runs yet."
        two: "The hinge loss or gradient is written, but the training does not converge."
        three: "The from-scratch linear SVM trains on a toy set and a boundary plot is shown."
      - description: "Library kernels started"
        one: "No scikit-learn SVM runs yet."
        two: "One kernel runs, with no plot or accuracy."
        three: "Linear, polynomial and RBF kernels run with accuracy reported."
      - description: "Questions for feedback"
        one: "No questions or notes."
        two: "A question or blocker is described, but not what you tried."
        three: "Specific questions about what is hard, with what you already tried."
      - description: "Submitted on time"
        one: "Submitted two or more days late, or not at all."
        two: "Submitted up to one day late."
        three: "Submitted on or before the due date and time."
      - description: "Documentation"
        one: "No comments or notes on what runs."
        two: "Some comments or notes, but a reader cannot tell how to run the draft."
        three: "Comments on the main steps and a short note saying what works, what does not, and how to run it."
      - description: "Files and organization"
        one: "Draft files are missing, scattered, or mixed with junk (checkpoints, caches, old copies)."
        two: "The draft files are there but loose, out of order, or with a few stray files."
        three: "One tidy submission with only the draft files, in the same order as the assignment's stages."
      - description: "Naming"
        one: "Draft files have default names (Untitled.ipynb, IMG_0042.jpg), and the file or function names the assignment specifies are not used."
        two: "Draft names are mostly clear, but the names the assignment specifies are not followed everywhere, or the naming style changes from file to file."
        three: "The names the assignment specifies are followed, and any other names are clear and use one convention throughout."
  rubric:
    - weight: 8
      description: "Stage 1: hard-margin, slack and hinge-loss derivation"
      preemerging: "A sentence or two, or the formulas copied with no explanation."
      beginning: "The three objectives are given, but the steps between them are missing or wrong."
      progressing: "Each step from hard-margin to slack to hinge loss is explained, with one small gap."
      proficient: "Each step from hard-margin to slack to hinge loss is explained, and you say in words what the margin and C control."
    - weight: 8
      description: "Stage 2: linear SVM from scratch by gradient descent on the hinge loss"
      preemerging: "Incomplete or does not run."
      beginning: "Runs, but fails the toy-data check (a sensible boundary, with training accuracy reported), or is hardcoded."
      progressing: "Runs and passes the toy-data check (a sensible boundary, with training accuracy reported), with one small defect."
      proficient: "Runs, passes the toy-data check (a sensible boundary, with training accuracy reported), and your notebook shows how you checked."
    - weight: 5
      description: "Stage 2 checkpoint: effect of C on margin width and misclassifications"
      preemerging: "A sentence or two with no evidence from your results."
      beginning: "Describes your results but names no plot, table or number from your run."
      progressing: "Cites specific numbers or plots from your run and explains the cause."
      proficient: "Cites specific numbers or plots, explains the cause, and says what you would change or test next."
    - weight: 9
      description: "Stage 3: scikit-learn SVC with linear, polynomial and RBF kernels, with a decision boundary plot for each"
      preemerging: "Missing, or no axis labels or legend."
      beginning: "Labeled, but does not show which kernel overfits or underfits."
      progressing: "Labeled and shows which kernel overfits or underfits, with one unclear part."
      proficient: "Labeled, shows which kernel overfits or underfits, and your write-up refers to it."
    - weight: 8
      description: "Stage 4: digits preprocessing, and a linear versus RBF comparison"
      preemerging: "Incomplete or does not run."
      beginning: "Runs, but fails a comparison of linear and RBF on the same split, or is hardcoded."
      progressing: "Runs and passes a comparison of linear and RBF on the same split, with one small defect."
      proficient: "Runs, passes a comparison of linear and RBF on the same split, and your notebook shows how you checked."
    - weight: 8
      description: "Stage 4: confusion matrix, per-class precision and recall, grid search, and support vector count"
      preemerging: "Missing, or no axis labels or legend."
      beginning: "Labeled, but does not show the per-class precision and recall, the best grid-search parameters and the support vector count."
      progressing: "Labeled and shows the per-class precision and recall, the best grid-search parameters and the support vector count, with one unclear part."
      proficient: "Labeled, shows the per-class precision and recall, the best grid-search parameters and the support vector count, and your write-up refers to it."
    - weight: 8
      description: "Stage 5: sensor dataset, with the scratch linear SVM and an RBF SVM compared"
      preemerging: "Incomplete or does not run."
      beginning: "Runs, but fails a comparison of the scratch SVM and the RBF SVM on the same data, or is hardcoded."
      progressing: "Runs and passes a comparison of the scratch SVM and the RBF SVM on the same data, with one small defect."
      proficient: "Runs, passes a comparison of the scratch SVM and the RBF SVM on the same data, and your notebook shows how you checked."
    - weight: 6
      description: "Stage 5: decision boundaries, support vectors, margin width and generalization"
      preemerging: "Missing, or no axis labels or legend."
      beginning: "Labeled, but does not show the support vectors, the margin and how well each model generalizes."
      progressing: "Labeled and shows the support vectors, the margin and how well each model generalizes, with one unclear part."
      proficient: "Labeled, shows the support vectors, the margin and how well each model generalizes, and your write-up refers to it."
    - weight: 6
      description: "Stage 5: proposed additional feature (and the robustness test, if you attempt it)"
      preemerging: "No feature is proposed."
      beginning: "A feature is named with no reason."
      progressing: "A feature is named with a reason it could improve separability."
      proficient: "A feature is named with a reason it could improve separability, and, if you attempted the optional robustness test, you report what happened."
    - weight: 5
      description: "Submitted on time"
      preemerging: "Not submitted before it closes, 10 days after the due date."
      beginning: "Submitted two or more days late, before it closes. The 10% per day late penalty also applies."
      progressing: "Submitted up to one day late. The 10% late penalty also applies."
      proficient: "Submitted on or before the due date and time."
    - weight: 3
      description: "Submission logistics"
      preemerging: "Wrong place or format, or split across several submissions."
      beginning: "Right place, but a wrong file type, several submissions, or links that do not open."
      progressing: "One submission with the right file types, with one broken link."
      proficient: "One submission on Canvas, right file types, every link opens."
    - weight: 4
      description: "Documented"
      preemerging: "Almost no comments or notes."
      beginning: "Some comments, but a reader cannot tell how to run it."
      progressing: "Code has comments on each function, notes explain each stage, and seeds are fixed, with one gap."
      proficient: "Code has comments on each function, notes explain each stage, seeds are fixed, and a reader can run it from the instructions alone."
    - weight: 3
      description: "All required files included"
      preemerging: "More than half of the items are missing."
      beginning: "One or two items are missing, empty, or will not open."
      progressing: "Every item is present, but one is incomplete."
      proficient: "Every item in What to Turn In is present, opens, and is complete: the notebook or scripts (scratch SVM and library SVM), the plots and confusion matrices, and the 2 to 3 page report."
    - weight: 3
      description: "Nothing extraneous"
      preemerging: "Build output, a virtual environment, large data files, a secret, or several old copies."
      beginning: "Several stray items (.DS_Store, __pycache__, .ipynb_checkpoints, old versions)."
      progressing: "One or two stray files that do not affect the work."
      proficient: "Only the required items, with no checkpoints, caches, environments, data dumps, old copies or secrets."
    - weight: 3
      description: "Well organized"
      preemerging: "The notebook or files are in no clear order, or cells fail when run top to bottom."
      beginning: "Some structure, but the order is hard to follow or the layout changes from section to section."
      progressing: "A clear structure with one inconsistency."
      proficient: "The notebook follows the stage order with a heading per stage, runs top to bottom without edits, and formatting is consistent."
    - weight: 3
      description: "Properly named"
      preemerging: "Default or unclear names (Untitled.ipynb, final2.py, x1), and the specified names are not used."
      beginning: "Some names are clear, but others are generic or the style changes from file to file."
      progressing: "Files say whose work they are and which assignment, in the same convention as your other course files, and names in code are clear and consistent. One exception."
      proficient: "Files say whose work they are and which assignment, in the same convention as your other course files, and names in code are clear and consistent."
    - weight: 10
      description: "Use of first-draft feedback"
      preemerging: "No sign the feedback was read."
      beginning: "The feedback is mentioned, but little changes."
      progressing: "The revision changes things in response to the feedback, and a short note says what changed and why."
      proficient: "The revision responds to the feedback throughout, and a short reflection says what changed, what did not, and why."
tags:
  - ai
  - machine-learning
  - classification
  - optimization
---

## What to Do

Work in one notebook and run the stages in order. A support vector machine (SVM) separates two classes with the widest possible **margin**. You will build a linear SVM yourself, use kernels from a library, and then try SVMs on two new problems. Fix your random seeds and list your library versions in the first cell.

### Stage 0: Setup

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_moons
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
np.random.seed(42)
```

### Stage 1: Theory

For separable data, the **hard-margin SVM** finds the widest margin:

$$
\begin{aligned}
\min_{\mathbf{w}, b} &\quad \frac{1}{2}\lVert \mathbf{w} \rVert^2 \\
\text{s.t.} &\quad y_i(\mathbf{w}^T \mathbf{x}_i + b) \ge 1, \quad i = 1,\dots,n.
\end{aligned}
$$

For data that is not separable, add **slack variables** $$\xi_i \ge 0$$ and a penalty $$C$$:

$$
\min_{\mathbf{w},b,\xi} \frac{1}{2}\lVert \mathbf{w} \rVert^2 + C\sum_i \xi_i
\quad \text{s.t. } y_i(\mathbf{w}^T\mathbf{x}_i + b) \ge 1 - \xi_i.
$$

Eliminating the slack gives the **hinge-loss form**, which we can minimize by gradient descent:

$$
\min_{\mathbf{w},b} \frac{1}{2}\lVert \mathbf{w} \rVert^2 + C \sum_i \max(0, 1 - y_i(\mathbf{w}^T\mathbf{x}_i + b)).
$$

1. In your report, explain each step from the hard-margin form to the hinge-loss form in your own words. What do the margin and $$C$$ control?

### Stage 2: A linear SVM from scratch

1. Read this class. It runs gradient descent on the hinge-loss objective. Run it on the toy data and look at the boundary.

```python
class LinearSVM:
    def __init__(self, C=1.0, lr=0.001, epochs=1000):
        self.C = C
        self.lr = lr
        self.epochs = epochs

    def fit(self, X, y):
        n, d = X.shape
        self.w = np.zeros(d)
        self.b = 0
        for _ in range(self.epochs):
            for i in range(n):
                margin = y[i] * (np.dot(self.w, X[i]) + self.b)
                if margin >= 1:
                    dw = self.w
                    db = 0
                else:
                    dw = self.w - self.C * y[i] * X[i]
                    db = -self.C * y[i]
                self.w -= self.lr * dw
                self.b -= self.lr * db

    def predict(self, X):
        return np.sign(np.dot(X, self.w) + self.b)

# Example on a toy dataset
X, y = make_blobs(n_samples=100, centers=2, random_state=0, cluster_std=1.2)
y = 2*(y - 0.5)  # {-1, +1}

svm = LinearSVM(C=1.0, lr=0.001, epochs=1000)
svm.fit(X, y)
y_pred = svm.predict(X)

acc = (y_pred == y).mean()
print("Training accuracy:", acc)

# Visualize decision boundary
xx, yy = np.meshgrid(np.linspace(X[:,0].min()-1, X[:,0].max()+1, 200),
                     np.linspace(X[:,1].min()-1, X[:,1].max()+1, 200))
Z = svm.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
plt.contourf(xx, yy, Z, alpha=0.3)
plt.scatter(X[:,0], X[:,1], c=y, cmap='bwr', edgecolor='k')
plt.title("Linear SVM Decision Boundary (from scratch)")
plt.show()
```

{:start="2"}
2. Try several values of $$C$$. What happens to the margin width and to the misclassified points?

### Stage 3: Kernels with scikit-learn

1. Run the three kernels on the moons data.

```python
from sklearn.svm import SVC

# Nonlinear dataset
X, y = make_moons(noise=0.2, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)

models = {
    "Linear": SVC(kernel="linear", C=1.0),
    "Polynomial": SVC(kernel="poly", degree=3, C=1.0),
    "RBF": SVC(kernel="rbf", gamma=1.0, C=1.0)
}

for name, model in models.items():
    model.fit(Xtr, ytr)
    acc = model.score(Xte, yte)
    print(f"{name} kernel accuracy: {acc:.3f}")
    # Plot decision boundary
    xx, yy = np.meshgrid(np.linspace(-1.5, 2.5, 300), np.linspace(-1.0, 1.5, 300))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    plt.figure()
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(Xte[:,0], Xte[:,1], c=yte, cmap='bwr', edgecolor='k')
    plt.title(f"{name} Kernel Decision Boundary")
    plt.show()
```

{:start="2"}
2. Compare the three boundaries. Which kernel overfits, and which underfits?

### Stage 4: Handwritten digits

Classify the digits from `sklearn.datasets.load_digits`. The code below scales the data and tunes an RBF SVM with a small grid search.

1. Run it, and look at the confusion matrix.

```python
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV

digits = load_digits()
X, y = digits.data, digits.target

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
Xtr, Xte, ytr, yte = train_test_split(X_scaled, y, test_size=0.3, random_state=0, stratify=y)

param_grid = {"C": [0.1, 1, 10], "gamma": [0.001, 0.01, 0.1]}
grid = GridSearchCV(SVC(kernel="rbf"), param_grid, cv=3)
grid.fit(Xtr, ytr)

print("Best parameters:", grid.best_params_)
y_pred = grid.best_estimator_.predict(Xte)

acc = accuracy_score(yte, y_pred)
print("Test accuracy:", acc)
ConfusionMatrixDisplay(confusion_matrix(yte, y_pred)).plot(cmap="Blues")
plt.title("SVM Digit Classification Confusion Matrix")
plt.show()
```

{:start="2"}
2. Add a **linear** SVM on the same split and compare it with the RBF model.
3. Report the per-class precision and recall (`classification_report` works), the best parameters, and the number of support vectors. Does class imbalance affect your results?
4. Optional: add PCA before the SVM.

### Stage 5: Detecting faulty sensors

Use a simulated temperature and humidity dataset. Label 0 is normal and label 1 is faulty.

```python
rng = np.random.default_rng(1)
n = 200
temp = np.r_[rng.normal(20, 2, n//2), rng.normal(35, 3, n//2)]
humid = np.r_[rng.normal(50, 5, n//2), rng.normal(30, 4, n//2)]
y = np.r_[np.zeros(n//2), np.ones(n//2)]
X = np.c_[temp, humid]

plt.scatter(X[:,0], X[:,1], c=y, cmap='bwr', edgecolor='k')
plt.xlabel("Temperature (°C)"); plt.ylabel("Humidity (%)")
plt.title("Simulated Environmental Data")
plt.show()
```

1. Train your **scratch linear SVM** from Stage 2 on this data.
2. Train an **RBF SVM** with scikit-learn and compare the two.
3. Plot the decision boundaries and the support vectors.
4. Discuss the margin width, the support vector count, and generalization.
5. Propose one **additional feature** (derived or nonlinear) that could make the classes easier to separate, and say why.
6. **Stretch (optional):** add Gaussian noise or shift the sensor distributions, and test how robust each model is.

### Report and first draft

Write a short report (2 to 3 pages) with your derivation, the effects of the parameters, and what you learned about generalization. Submit a first draft by its due date and use its feedback in your final draft.

## What to Turn In

Submit one ZIP on Canvas per student. Name files so they say whose work they are and which assignment, in the same convention as your other course files. It holds:

1. Your notebook or scripts with the **scratch linear SVM** and the **library kernel SVMs**.
2. Plots of the decision boundaries and the confusion matrices.
3. Your 2 to 3 page report: the derivation, parameter effects, generalization, and the reasoning behind your feature or robustness test.
4. Fixed random seeds and code comments.

Leave out downloaded datasets, model checkpoints, virtual environments, `__pycache__`, `.ipynb_checkpoints`, and OS and IDE files (`.DS_Store`, `.idea`, `.vscode`). In a Git repository, add a `.gitignore` for them.

## How It Is Graded

The rubric has a row for each stage, then rows for timing, files, and use of the first-draft feedback.

## Self-Check

- [ ] You explained each step of the derivation, and what $$C$$ controls.
- [ ] Your scratch SVM and the library SVM give similar boundaries on the sensor data.
- [ ] Every plot has axis labels, and your report refers to it.
- [ ] The notebook runs top to bottom, and the ZIP holds only the required items.
