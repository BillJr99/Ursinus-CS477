---
layout: assignment
permalink: Assignments/SupportVectorMachines
title: "Assignment: Support Vector Machines (SVM) — From Scratch and with Libraries"

info:
  points: 100
  goals:
    - Understand the geometric and optimization foundations of linear SVMs.
    - Implement a linear SVM from scratch using gradient descent and hinge loss.
    - Use scikit-learn's SVM implementation for nonlinear kernels and comparison.
    - Analyze margins, support vectors, and kernel behavior visually.
    - Solve a scaffolded applied problem creatively with SVM concepts.
  purpose: "This assignment builds understanding of SVMs from geometric intuition to implementation. You will derive the primal objective, implement it, use libraries, and apply SVMs to a novel dataset."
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
        one: "Submitted more than 2 days after the first-draft due date, or not at all."
        two: "Submitted 1 to 2 days after the first-draft due date."
        three: "Submitted by the first-draft due date."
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
      preemerging: "Your derivation or explanation of the hard-margin problem, the slack-variable form and the primal hinge-loss form: no answer, or an answer that does not address the question."
      beginning: "Your derivation or explanation of the hard-margin problem, the slack-variable form and the primal hinge-loss form: an answer in a sentence with no reason."
      progressing: "Your derivation or explanation of the hard-margin problem, the slack-variable form and the primal hinge-loss form: a correct answer with a reason from the course material or your results."
      proficient: "Your derivation or explanation of the hard-margin problem, the slack-variable form and the primal hinge-loss form: a correct answer with a reason and an example or number from your own work."
    - weight: 10
      description: "Stage 2: linear SVM from scratch by gradient descent on the hinge loss"
      preemerging: "Your code for the from-scratch linear SVM is incomplete or does not run."
      beginning: "Your code for the from-scratch linear SVM runs but gives wrong results when checked against a separable toy dataset, with the learned boundary and accuracy shown, or you hardcoded the answer."
      progressing: "Your code for the from-scratch linear SVM runs and gives correct results when checked against a separable toy dataset, with the learned boundary and accuracy shown, with one small defect or missing check."
      proficient: "Your code for the from-scratch linear SVM runs and gives correct results when checked against a separable toy dataset, with the learned boundary and accuracy shown, and your submission shows how you verified it."
    - weight: 5
      description: "Stage 2 checkpoint: effect of C on margin width and misclassifications"
      preemerging: "Your discussion of your discussion of the C experiment (several C values, margin width and misclassifications) is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the C experiment (several C values, margin width and misclassifications) describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the C experiment (several C values, margin width and misclassifications) cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the C experiment (several C values, margin width and misclassifications) cites specific results, explains the cause, and says what you would change or test next."
    - weight: 9
      description: "Stage 3: scikit-learn SVC with linear, polynomial and RBF kernels"
      preemerging: "Your figure for the decision boundary for each kernel is missing, or has no axis labels or legend."
      beginning: "Your figure for the decision boundary for each kernel is labeled but does not show which kernel overfits or underfits."
      progressing: "Your figure for the decision boundary for each kernel is labeled and shows which kernel overfits or underfits, with one unclear part."
      proficient: "Your figure for the decision boundary for each kernel is labeled, shows which kernel overfits or underfits, and your written discussion refers to it."
    - weight: 8
      description: "Stage 4: digits preprocessing and linear versus RBF comparison"
      preemerging: "Your code for the scaling, split, optional PCA, and linear and RBF SVM comparison on load_digits is incomplete or does not run."
      beginning: "Your code for the scaling, split, optional PCA, and linear and RBF SVM comparison on load_digits runs but gives wrong results when checked against reported test accuracy for each kernel, or you hardcoded the answer."
      progressing: "Your code for the scaling, split, optional PCA, and linear and RBF SVM comparison on load_digits runs and gives correct results when checked against reported test accuracy for each kernel, with one small defect or missing check."
      proficient: "Your code for the scaling, split, optional PCA, and linear and RBF SVM comparison on load_digits runs and gives correct results when checked against reported test accuracy for each kernel, and your submission shows how you verified it."
    - weight: 8
      description: "Stage 4: confusion matrix, per-class precision and recall, grid search and support vector count"
      preemerging: "Your discussion of your discussion of the digits evaluation (confusion matrix, per-class precision and recall, the C and gamma grid search, and the best model's support vector count with class imbalance) is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the digits evaluation (confusion matrix, per-class precision and recall, the C and gamma grid search, and the best model's support vector count with class imbalance) describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the digits evaluation (confusion matrix, per-class precision and recall, the C and gamma grid search, and the best model's support vector count with class imbalance) cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the digits evaluation (confusion matrix, per-class precision and recall, the C and gamma grid search, and the best model's support vector count with class imbalance) cites specific results, explains the cause, and says what you would change or test next."
    - weight: 8
      description: "Stage 5: sensor dataset, scratch linear SVM and RBF SVM comparison"
      preemerging: "Your code for the simulated temperature and humidity dataset, your Stage 2 SVM class on it, and the scikit-learn RBF SVM is incomplete or does not run."
      beginning: "Your code for the simulated temperature and humidity dataset, your Stage 2 SVM class on it, and the scikit-learn RBF SVM runs but gives wrong results when checked against reported accuracy for both models, or you hardcoded the answer."
      progressing: "Your code for the simulated temperature and humidity dataset, your Stage 2 SVM class on it, and the scikit-learn RBF SVM runs and gives correct results when checked against reported accuracy for both models, with one small defect or missing check."
      proficient: "Your code for the simulated temperature and humidity dataset, your Stage 2 SVM class on it, and the scikit-learn RBF SVM runs and gives correct results when checked against reported accuracy for both models, and your submission shows how you verified it."
    - weight: 6
      description: "Stage 5: decision boundaries, support vectors, margin width and generalization"
      preemerging: "Your figure for the decision boundary and support vector plot is missing, or has no axis labels or legend."
      beginning: "Your figure for the decision boundary and support vector plot is labeled but does not show margin width, support vector count and a generalization discussion."
      progressing: "Your figure for the decision boundary and support vector plot is labeled and shows margin width, support vector count and a generalization discussion, with one unclear part."
      proficient: "Your figure for the decision boundary and support vector plot is labeled, shows margin width, support vector count and a generalization discussion, and your written discussion refers to it."
    - weight: 6
      description: "Stage 5: proposed additional feature, and robustness test if attempted"
      preemerging: "Your discussion of your discussion of the proposed derived or nonlinear feature (why it should improve separability, and any noise or shift test) is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the proposed derived or nonlinear feature (why it should improve separability, and any noise or shift test) describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the proposed derived or nonlinear feature (why it should improve separability, and any noise or shift test) cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the proposed derived or nonlinear feature (why it should improve separability, and any noise or shift test) cites specific results, explains the cause, and says what you would change or test next."
    - weight: 3
      description: "Submitted on time"
      preemerging: "Submitted 6 to 10 days after the due date."
      beginning: "Submitted 3 to 5 days after the due date."
      progressing: "Submitted 1 to 2 days after the due date."
      proficient: "Submitted by the due date. (The 10% per day late penalty and the 10 day closing date in the syllabus are applied separately.)"
    - weight: 3
      description: "Submission logistics"
      preemerging: "Submitted in the wrong place or format, or split across several submissions, so the grader has to ask for it."
      beginning: "Submitted in the right place, but with the wrong file type, more than one submission, or links that do not open."
      progressing: "Submitted once in the right place with the right file types, with one broken link or stray file."
      proficient: "One submission, in the course submission system (Canvas) as the page lists, correct file types, and every link opens."
    - weight: 4
      description: "Documentation"
      preemerging: "Almost no comments or notes, and a reader cannot tell how to run your work."
      beginning: "Some comments or notes, but a reader cannot tell what each stage does or how to run it."
      progressing: "Code has docstrings or comments on each function, markdown notes explain each stage, and seeds, hyperparameters and library versions are listed, with one gap."
      proficient: "Code has docstrings or comments on each function, markdown notes explain each stage, and seeds, hyperparameters and library versions are listed, and a reader can run it from the instructions alone."
    - weight: 3
      description: "All required files included"
      preemerging: "More than half of the items in What to Turn In are missing."
      beginning: "One or two required items are missing, empty, or will not open."
      progressing: "Every required item is present and opens, but one is incomplete."
      proficient: "Every item in What to Turn In is present, opens, and is complete: the notebook or scripts (linear SVM from scratch and kernel SVMs), the decision-boundary plots and confusion matrices, and the 2 to 3 page report."
    - weight: 3
      description: "Nothing extraneous"
      preemerging: "The submission includes build output, a virtual environment, large data files, a secret, or several old copies."
      beginning: "The submission includes several stray items (.DS_Store, __pycache__, .ipynb_checkpoints, duplicate or old versions)."
      progressing: "One or two stray files that do not affect the work."
      proficient: "Only the required items: no checkpoints, caches, virtual environments, data dumps, old copies or secrets."
    - weight: 3
      description: "Organization"
      preemerging: "The notebook or files are in no clear order, or cells fail when run top to bottom."
      beginning: "Some structure, but the order is hard to follow or the layout changes from section to section."
      progressing: "A clear structure with one inconsistency."
      proficient: "The notebook follows the stage order with a heading per stage, runs top to bottom without edits, and formatting is consistent."
    - weight: 3
      description: "Naming"
      preemerging: "Files and code have default or unclear names (Untitled.ipynb, final2.py, x1), and the names the assignment specifies are not used."
      beginning: "Some names are clear or follow the assignment, but others are generic, or the naming style is inconsistent."
      progressing: "The names the assignment specifies are followed (for example LinearSVM, fit, predict, C, gamma, X_train, y_train), and any other names are clear and use one convention throughout, with one exception."
      proficient: "The names the assignment specifies are followed (for example LinearSVM, fit, predict, C, gamma, X_train, y_train), and any other names are clear and use one convention throughout. No particular convention is required."
    - weight: 10
      description: "Use of first-draft feedback"
      preemerging: "No sign that the first-draft feedback was read, and the revision does not mention it."
      beginning: "The feedback is mentioned, but the revision changes little."
      progressing: "The revision changes things in response to the feedback, and a short note says what changed and why."
      proficient: "The revision responds to the feedback throughout, and a short reflection says what changed, what did not, and why."
tags:
  - ai
  - machine-learning
  - classification
  - optimization
---

# Overview

Support Vector Machines (SVMs) are a cornerstone of classical machine learning, balancing **margin maximization** with **empirical risk minimization**. In this assignment, you will first implement a linear SVM classifier **from scratch**, then apply **kernelized SVMs** using libraries, and finally solve a small creative application problem.

---

## Stage 0 — Setup

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_moons
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
np.random.seed(42)
```

---

## Stage 1 — Linear SVM Theory and Derivation

We begin with the **hard-margin SVM** for separable data. The optimization problem is:

$$
\begin{aligned}
\min_{\mathbf{w}, b} &\quad \frac{1}{2}\lVert \mathbf{w} \rVert^2 \\
\text{s.t.} &\quad y_i(\mathbf{w}^T \mathbf{x}_i + b) \ge 1, \quad i = 1,\dots,n.
\end{aligned}
$$

For non-separable data, introduce **slack variables** $$\xi_i \ge 0$$ and penalty parameter $C$:

$$
\min_{\mathbf{w},b,\xi} \frac{1}{2}\lVert \mathbf{w} \rVert^2 + C\sum_i \xi_i
\quad \text{s.t. } y_i(\mathbf{w}^T\mathbf{x}_i + b) \ge 1 - \xi_i.
$$

In the **primal hinge-loss form**, we solve:

$$
\min_{\mathbf{w},b} \frac{1}{2}\lVert \mathbf{w} \rVert^2 + C \sum_i \max(0, 1 - y_i(\mathbf{w}^T\mathbf{x}_i + b)).
$$

---

## Stage 2 — Linear SVM from Scratch

We implement gradient descent on the primal hinge-loss objective.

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

**Checkpoint:** Test with different $C$ values and observe margin width and misclassifications.

---

## Stage 3 — scikit-learn SVMs with Kernels

We now use `sklearn.svm.SVC` for flexible kernels (linear, polynomial, RBF).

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

**Checkpoint:** Compare decision boundaries for each kernel. Which one overfits or underfits?

---

## Stage 4 — Creative Problem: Classifying Handwritten Digits (Setup + Scaffold)

We now move beyond toy datasets to a more meaningful but tractable task. You will train SVMs to classify **handwritten digits** from `sklearn.datasets.load_digits`.

**Goal.**
1. Implement preprocessing (scaling, splitting, optionally PCA).  
2. Compare linear vs. RBF kernel SVMs.  
3. Evaluate confusion matrix and per-class precision/recall.  
4. Optimize hyperparameters ($C$, $$\gamma$$) using a small grid search.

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

**Checkpoint:** Report the number of support vectors for the best model and discuss class imbalance effects.

---

## Stage 5 — Scaffolded Challenge: SVMs for Environmental Sensing (Creative)

You will now solve a **new problem** using SVMs. The goal is to detect whether an environmental sensor reading indicates **normal** or **faulty** conditions.

### Dataset Setup (Provided)

Simulate a two-feature dataset representing two sensors: temperature and humidity. Label 0 = normal, 1 = faulty.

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

### Your Tasks

1. Implement **from-scratch linear SVM** on this dataset (reuse Stage 2 class).  
2. Compare against **RBF kernel SVM** using scikit-learn.  
3. Visualize decision boundaries and support vectors.  
4. Discuss **margin width**, **support vector count**, and **generalization**.  
5. Propose an **additional feature** (derived or nonlinear) that could improve separability.

**Stretch goal:** Add Gaussian noise or shift sensor distributions and evaluate model robustness.

---

## What to Turn In

1. Your notebook or scripts implementing **linear SVM (scratch)** and **kernel SVM (library)**.  
2. Plots of decision boundaries and confusion matrices for each section.  
3. A short (2–3 page) report describing derivations, parameter effects, and reflections on generalization.  
4. In the creative section, include your reasoning for feature engineering or robustness tests.  
5. Reproducibility: Fix random seeds and include code comments.
6. Submit everything as one ZIP file on the course Learning Management System (Canvas). Submit one ZIP per student.
7. Name files clearly and use the same naming convention throughout. This page requires no particular names.
8. Do not include downloaded datasets, model checkpoints, virtual environments, `__pycache__`, `.ipynb_checkpoints`, or OS and IDE files (`.DS_Store`, `.idea`, `.vscode`). If you submit a Git repository, add a `.gitignore` for them.

---
