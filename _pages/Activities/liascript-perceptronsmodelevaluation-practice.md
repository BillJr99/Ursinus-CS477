<!--
author:   William M. Mongan
language: en
narrator: US English Male

comment: Render with https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-perceptronsmodelevaluation-practice.md

import: https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md

link:   https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-4
        https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap

-->

# Model Evaluation and SVMs: Practice

This is the self-paced companion to the [Model Evaluation for Linear & Logistic Regression deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-perceptronsmodelevaluation.md). Work through it after class: the max-margin idea, hard and soft margins, hinge loss and kernels, with the derivations and questions.

---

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

---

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

Have teams answer the hinge-loss question from the formula on the slide before you comment. For the Do, ask each team to commit to a direction and give a reason in terms of how much the model is penalized. Listen for students who guess without connecting C to the penalty. Come back to this at the main deck's [Tuning C and gamma](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-perceptronsmodelevaluation.md) slide.

</details>

---

## Kernels

The dual form of the SVM uses only inner products $\mathbf{x}_i^\top \mathbf{x}_j$. Swap them for a **kernel** $K(\mathbf{x}_i,\mathbf{x}_j)$ and the SVM works in a high-dimensional feature space without ever building it.

- **RBF (Gaussian):** $K(\mathbf{x},\mathbf{x}') = \exp(-\gamma \lVert \mathbf{x} - \mathbf{x}' \rVert^2)$. Larger $\gamma$ gives narrower kernels and more complex boundaries. Smaller $\gamma$ gives smoother ones.
- **Polynomial:** $K(\mathbf{x},\mathbf{x}') = (\mathbf{x}^\top \mathbf{x}' + c)^d$.

Support vectors are the training points with nonzero dual weights, and they define the boundary.

**Discuss:** Why can a linear SVM not separate two concentric circles, and what must a kernel do?

**Do:** Predict which of linear and RBF will score a higher AUC on the circles data, in the main deck's [Linear vs. RBF in scikit-learn](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-perceptronsmodelevaluation.md) cell.

<details><summary>Speaker notes</summary>

Give teams a few minutes to sketch the circles before they discuss. Ask them what the kernel must do and to say it in their own words. For the Do, have each team commit to a prediction in writing before the next cell runs. Compare predictions with the results afterward.

</details>
