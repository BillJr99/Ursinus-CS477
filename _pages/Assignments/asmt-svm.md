---
layout: textbook
permalink: Assignments/SupportVectorMachines
title: "Assignment: Support Vector Machines (SVM) - From Scratch and with Libraries"

info:
  goals:
    - Understand the geometric and optimization foundations of linear SVMs.
    - Implement a linear SVM from scratch using gradient descent and hinge loss.
    - Use scikit-learn's SVM implementation for nonlinear kernels and comparison.
    - Analyze margins, support vectors, and kernel behavior visually.
    - Solve a scaffolded applied problem creatively with SVM concepts.
  purpose: "To build SVMs from geometric intuition to working code: derive the objective, train a linear SVM by gradient descent, use kernels from scikit-learn, and apply SVMs to two new datasets."
  concepts:
    - Margin maximization and separating hyperplanes
    - Hinge loss and regularization
    - Kernel trick (polynomial, RBF)
    - Model complexity vs. generalization
  tasks:
    - Derive and implement linear SVM from scratch using hinge loss and gradient descent.
    - Apply scikit-learn SVMs with kernels to visualize decision boundaries.
    - Solve a new classification problem using SVMs (with scaffolding provided).
tags:
  - ai
  - machine-learning
  - classification
  - optimization
---

> **Optional practice.** This page is optional: it is not graded and not handed in. Work it to check your own understanding.

> **Workload:** about 10 to 14 hours. The scratch SVM and the digits grid search take the longest.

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

*You should see:* the setup cell runs, and the seed is fixed.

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

*You should see:* the hard-margin and soft-margin objectives written out, and a sentence on what $C$ controls.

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

*You should see:* the scratch SVM trains on the toy data and prints a training accuracy near 1.0 with a sensible boundary.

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

*You should see:* three decision boundaries, with the RBF one wrapping the moons and the linear one missing them.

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

*You should see:* a confusion matrix, per-class precision and recall, the best grid parameters and a support-vector count.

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

*You should see:* the scratch and RBF boundaries on the sensor data, the support vectors marked, and a margin width you can defend.

### Report

Write a short report (2 to 3 pages) with your derivation, the effects of the parameters, and what you learned about generalization.

## Self-Check

- [ ] You explained each step of the derivation, and what $$C$$ controls.
- [ ] Your scratch SVM and the library SVM give similar boundaries on the sensor data.
- [ ] Every plot has axis labels, and your report refers to it.
- [ ] The notebook runs top to bottom, and your work is together and easy to read.
