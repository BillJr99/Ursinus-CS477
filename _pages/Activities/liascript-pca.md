<!--
author:   William M. Mongan
language: en
narrator: US English Male

comment: Render with https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-pca.md

import: https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md

link:   https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-4
        https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap

-->

# Principal Component Analysis from Scratch, Fisher Separability, and Singular Value Decomposition

Real data has many features, and many of them repeat each other or add noise. **Principal Component Analysis (PCA)** finds a few new features that keep most of the useful variation. We build it from geometry and averages, connect it to eigenvectors and the **Singular Value Decomposition (SVD)**, and then ask when it helps a classifier.

**By the end of today you can:**

- Center data and compute a covariance matrix by hand
- Explain why the top eigenvector of the covariance matrix is the direction of most variance
- Run PCA by hand on a tiny dataset, with eigenvectors and with SVD
- Choose the number of components $k$
- Say when PCA helps a classifier, and avoid data leakage when you use it

**Roles:** one driver runs the notebook, one recorder keeps the projection table, one checker recomputes one variance, and one reporter shares one disagreement. Rotate every section.

**Today's Plan**

1. Why PCA: redundant and noisy features.
2. Centering and the covariance matrix.
3. The top eigenvector and the Rayleigh quotient.
4. PCA by hand, then the SVD.
5. Choosing $k$, Fisher separability, and leakage.

After class, the notebook, the Iris classification pipeline, the metrics and the exercises are in the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-pca-practice.md).

<details><summary>Speaker notes</summary>

You do not need linear algebra beyond matrix multiplication to follow today. I will introduce eigenvectors and the SVD as we need them. The thread is one question asked three ways: which direction does the data stretch the most? We will answer it with geometry, with calculus, and with matrix factorization, and all three agree.

</details>

## Why PCA?

Many datasets have redundant or noisy features. Training on all of them can:

- **Overfit**, by picking up noise
- Run slowly, since more dimensions cost more
- Be hard to visualize
- Suffer the **curse of dimensionality**: distances lose meaning as $d$ grows

PCA finds a few **principal components**, which are new features with three properties:

- They are **uncorrelated** (orthogonal directions).
- They are ordered by **explained variance**: PC1 captures the most, then PC2, and so on.
- They need **no labels**, so PCA is unsupervised.

Picture a cloud of points. PCA finds the axes of the ellipse (or ellipsoid) around it. The longest axis is PC1.

**Discuss:** You have 100 sensor readings per sample, and many of them track each other. What would you hope PC1 captures?

<details><summary>Speaker notes</summary>

Take two or three guesses before offering anything. Ask what it would mean for sensors to track each other, and what would be left over. Close by naming the payoff: compress, denoise, visualize, and often improve a simple classifier downstream.

</details>

## Data as Points in Space

Each example is a point with $d$ coordinates, one per feature. For 2 features we draw a plane. For 4 features it is a 4D cloud, but we reason the same way.

We care about three questions:

- Where is the cloud centered?
- In which direction is it most stretched?
- Can we rotate the axes to line up with the stretch?

PCA rotates the coordinate system so the axes line up with the directions of **maximum variance**.

**Do:** Sketch points near the line $y \approx 2x$. Draw where PC1 and PC2 go.

<details><summary>Speaker notes</summary>

Walk the room while students sketch. Look for PC2 drawn at a slant instead of at a right angle, and for axes that miss the slope of 2. Have two students compare sketches, then ask what you would lose by keeping only one of the two axes.

</details>

## Centering and Covariance

**Center** the data by subtracting each feature's mean. With $X \in \mathbb{R}^{n \times d}$ (rows are samples, columns are features), the column means are $\mu_j = \frac{1}{n}\sum_{i} X_{ij}$ and the centered data is $\tilde{X} = X - \mathbf{1}\mu^\top$.

The **covariance matrix** measures how features vary together:

$$
C = \frac{1}{n-1} \tilde{X}^\top \tilde{X} \in\mathbb{R}^{d\times d}.
$$

- $C_{jj}$ is the variance of feature $j$.
- $C_{jk}$ is the covariance of features $j$ and $k$.
- $C$ is **symmetric**.

We divide by $n-1$ so $C$ is an unbiased estimate of the population covariance when the mean comes from the data.

**Do:** For the centered data below, compute $C$. Where does the cloud lie?

$$
\tilde{X}=\begin{bmatrix}
-1 & -1 \\
0 & 0 \\
1 & 1
\end{bmatrix}
$$

<details><summary>Speaker notes</summary>

Have students compute $C$ on paper and compare. Watch for forgetting the divide by $n-1$ and for mixing up variances with covariances. Then set up the goal: find the direction $w$ of largest variance.

</details>

## Variance Along a Direction

For a unit vector $w$, the projection of the data is $z = \tilde{X}w$, one number per sample. Its variance is

$$
\mathrm{Var}(z) = \frac{1}{n-1}\|\tilde{X}w\|^2 = w^\top C w.
$$

Here $w$ says *which way to look*. If $w = (0.7, 0.7)$, then $z = 0.7x_1 + 0.7x_2$ blends both features equally.

The function $w \mapsto w^\top C w$ over unit vectors is the **Rayleigh quotient**. For symmetric $C$, its maximum is the **top eigenvalue**, reached at the **top eigenvector**. That links "the most variable direction" to eigenvectors.

**Discuss:** Why must we force $\|w\| = 1$?

<details><summary>Speaker notes</summary>

Have students try $(0.7, 0.7)$ and $(7, 7)$ on the formula. Listen for comparing directions fairly. The next slides show why the answer is an eigenvector.

</details>

## Eigenvectors and Eigenvalues

An **eigenvector** $v$ of $C$ with **eigenvalue** $\lambda$ satisfies $Cv=\lambda v$. For a covariance matrix, $\lambda\ge 0$ and eigenvectors for different eigenvalues are **orthogonal**.

Picture $C$ turning circles into ellipses. The eigenvectors are the ellipse axes, and the axis lengths are proportional to $\sqrt{\lambda}$.

**Example.** For $C=\begin{bmatrix}1&1\\1&1\end{bmatrix}$, solve $\det(C-\lambda I)=0$:

$$
(1-\lambda)^2-1=0 \Rightarrow \lambda\in\{0,2\}.
$$

- For $\lambda=2$, $v\propto (1,1)$. This is **PC1**: both coordinates move together.
- For $\lambda=0$, $v\propto (1,-1)$. This is **PC2**: one goes up as the other goes down.

The **explained variance ratio** is $\text{EVR}_k=\lambda_k/\sum_j \lambda_j$. Here the total is 2, so $\text{EVR}_1=1$ and PC1 explains all the variance.

**Discuss:** The points lie on $x=y$. Why is the variance along $(1,-1)$ zero?

<details><summary>Speaker notes</summary>

Have students sketch the projection onto $(1,-1)$ and say it in their own words. Then connect eigenvalue size to structure: the top eigenvectors capture the shared structure and the low-variance directions are mostly noise.

</details>

## A Second Example: Two Directions of Variance

A six-point example with $C=\begin{bmatrix}2 & 0.4\\0.4 & 2\end{bmatrix}$ gives $\lambda_1=2.4$ along the diagonal and $\lambda_2=1.6$ along the anti-diagonal. The full computation is in the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-pca-practice.md).

**Do:** Check $C_{11}$: add up the squares of the first column and divide by 5.

<details><summary>Speaker notes</summary>

The computation is in the practice deck. Compare the two eigenvalues and ask whether dropping PC2 here would cost as much as it did in the last example.

</details>

## Deriving PCA with a Lagrange Multiplier

We maximize $w^\top C w$ subject to $\|w\|=1$. The full derivation, which turns the constraint into $Cw=\alpha w$, is in the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-pca-practice.md).

**Discuss:** What does the constraint $w^\top w = 1$ do to the problem? What happens without it?

<details><summary>Speaker notes</summary>

The derivation is in the practice deck. Ask for a sharp answer and have students say why the answer is an eigenvector.

</details>

## PCA by Hand

Three samples: $X = \begin{bmatrix} 2 & 0 \\ 0 & 2 \\ 1 & 1 \end{bmatrix}$.

1. **Center.** The mean is $\mu = (1, 1)$, so $\tilde{X} = \begin{bmatrix} 1 & -1 \\ -1 & 1 \\ 0 & 0 \end{bmatrix}$.
2. **Covariance.** $C = \frac{1}{2}\tilde{X}^\top\tilde{X} = \begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}$.
3. **Eigenvalues.** $(1-\lambda)^2 - 1 = 0$ gives $\lambda_1 = 2,\ \lambda_2 = 0$.
4. **Eigenvectors.** $v_1 = (1,-1)/\sqrt{2}$ and $v_2 = (1,1)/\sqrt{2}$.
5. **Project.** With $V = [v_1, v_2]$, the scores are $Z = \tilde{X}V = \frac{1}{\sqrt{2}}\begin{bmatrix} 2 & 0 \\ -2 & 0 \\ 0 & 0 \end{bmatrix}$.

The second column of $Z$ is all zeros, so PC2 carries no variance. We can drop it and go from 2D to 1D with no loss.

**Do:** Cover the slide and redo steps 1 and 2 on your own.

<details><summary>Speaker notes</summary>

PCA is a change of basis. We switched from the feature axes to the eigenbasis, and the new second axis turns out to be useless. This is the essence of dimensionality reduction: find a rotation that compresses redundant dimensions. Check that your C matches, because every later step depends on it.

</details>

## From PCA to SVD

The **SVD** factors the centered data: $\tilde{X}=U\Sigma V^\top$, where $U$ and $V$ have orthonormal columns and $\Sigma$ holds nonnegative **singular values**. Plug it into the covariance:

$$
C=\tfrac{1}{n-1}\tilde{X}^\top\tilde{X}
=V\left(\tfrac{\Sigma^2}{n-1}\right)V^\top.
$$

So the columns of $V$ are the principal directions, and $\lambda_k=\sigma_k^2/(n-1)$. SVD gives PCA without ever forming $C$.

| Method | Equation | Output |
|--------|-----------|--------|
| Eigen-decomposition | $C v = \lambda v$ | eigenvectors of $C$ |
| Lagrangian | $Cw = \alpha w$ | $w = v$, $\alpha = \lambda$ |
| SVD | $\tilde{X} = U \Sigma V^\top$ | $V$ = eigenvectors, $\Sigma^2/(n-1)$ = eigenvalues |

All three give the same PCs. Only the computation differs. In practice we prefer SVD because it is numerically stable and handles rank-deficient data.

**Discuss:** For the earlier example, the singular values are $\sigma_1 = 2$ and $\sigma_2 = 0$. Predict $\lambda_1$ and $\lambda_2$.

<details><summary>Speaker notes</summary>

Have students commit to numbers on paper first, using $\lambda_k=\sigma_k^2/(n-1)$ and the number of samples in the PCA by Hand slide. Watch for forgetting to divide, and for dividing by n instead of n-1. Then have them compare against the eigenvalues from the covariance matrix. For the geometric picture, say that the SVD describes any matrix as a rotation, then a scaling, then another rotation. A step-by-step SVD of this same example is in the practice deck.

</details>

## Choosing the Number of Components

- **Scree plot:** plot $\lambda_k$ against $k$ and look for the elbow.
- **EVR threshold:** take the smallest $k$ with $\sum_{j\le k} \lambda_j / \sum_j \lambda_j \ge \tau$, for example 0.95.
- **Validation:** pick the $k$ that gives the best downstream score, such as macro F1.

**Whitening** rescales the scores so each PC has unit variance: $Z_\text{white}=Z\Lambda_k^{-1/2}$. The features become uncorrelated with covariance near $I$. But it amplifies noise when an eigenvalue is tiny.

**Do:** The eigenvalues are $[4, 1]$. What do you divide each PC by to whiten it?

<details><summary>Speaker notes</summary>

Let students try it on paper. Listen for dividing by the eigenvalue instead of its square root, and ask them to check the variance of the result. Whitening is useful for methods that assume round clouds, but be careful: a tiny eigenvalue is mostly noise, and dividing by it blows that noise up.

</details>

## PCA as Best Low-Rank Reconstruction

PCA also gives the best rank-$k$ approximation of $\tilde{X}$. If $\tilde{X}=U\Sigma V^\top$, keep the top $k$ singular values: $\hat{X}=U_k\Sigma_k V_k^\top$.

**Eckart-Young theorem:** among all rank-$k$ matrices, this $\hat{X}$ minimizes $\|\tilde{X}-\hat{X}\|_F$.

The total "energy" is $\|\tilde{X}\|_F^2=\sum_i \sigma_i^2 = (n-1)\sum_j\lambda_j$, so keeping the top singular values keeps the largest share of the variance.

**Discuss:** If $\Sigma = \text{diag}(5, 2, 1)$, what share of the energy does a rank-1 approximation keep?

<details><summary>Speaker notes</summary>

Watch for students who use the singular values directly instead of their squares. Ask what the "energy" formula on the slide says to add up. After the check, tie it to image compression: keep the big singular values, throw away the small ones, and the picture still looks fine.

</details>

## PCA from Scratch in Code

```python
import numpy as np

def pca_from_scratch(X, n_components=None):
    # Returns (mean, components, eigenvalues, explained_variance_ratio, Z, C)
    X = np.asarray(X)
    mu = X.mean(axis=0)               # column-wise means
    Xc = X - mu                       # center
    C = (Xc.T @ Xc) / (len(Xc) - 1)   # covariance
    eigvals, eigvecs = np.linalg.eigh(C)  # eigen-decomposition (symmetric)
    order = np.argsort(eigvals)[::-1]     # sort descending
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    if n_components is not None:
        eigvecs = eigvecs[:, :n_components]
        eigvals = eigvals[:n_components]
    total_var = np.linalg.eigvalsh(C).sum()
    evr = eigvals / total_var         # explained variance ratio
    Z = (Xc @ eigvecs)                # projections
    return mu, eigvecs, eigvals, evr, Z, C
```

Run it on the three-sample example from the slide above:

```python
X = np.array([[2., 0.], [0., 2.], [1., 1.]])
mu, eigvecs, eigvals, evr, Z, C = pca_from_scratch(X)
print("eigenvalues:", eigvals)
print("explained variance ratio:", evr)
```

The printout is `[2. 0.]` and `[1. 0.]`, which matches the eigenvalues and the
explained variance ratio from the by-hand example.

- `eigh` uses the symmetry of $C$ and returns real eigenpairs.
- Sorting orders the components by importance.
- `Z` holds the **scores**, the coordinates in PC space.
- The columns of `eigvecs` are the **loadings**: how much each original feature contributes to a PC.

**Do:** Run it on the three-sample example. Check that the eigenvalues are 2 and 0.

<details><summary>Speaker notes</summary>

Compare with scikit-learn's `PCA`: its `explained_variance_` matches our eigenvalues, and its `explained_variance_ratio_` matches our EVR. Its `components_` matches our eigenvectors up to sign, and a flipped sign is the same direction. Production code uses SVD instead of forming C, for stability.

</details>

## Fisher Separability

For a 1D projection, the **Fisher score** is

$$
S_F = \frac{(\mu_1 - \mu_2)^2}{\sigma_1^2 + \sigma_2^2},
$$

where $\mu_k$ and $\sigma_k^2$ are each class's mean and variance in the projected space. For many classes, average it over pairs.

PC1 maximizes overall variance. If the between-class spread is a large share of that variance, PC1 tends to separate the classes and $S_F$ rises. That is not guaranteed, so check it on your data.

Fisher's criterion is the 1D idea behind **Linear Discriminant Analysis (LDA)**, which maximizes between-class over within-class scatter directly. PCA is unsupervised, and LDA is supervised.

**Discuss:** Draw two classes where PC1 does *not* separate them.

<details><summary>Speaker notes</summary>

Have students draw before anyone speaks, then swap drawings and check each other's. Ask what direction PC1 would take on the drawing and where the classes land after projecting. Watch for drawings where the classes are far apart in the direction of most variance, since those do not make the point. Use the best drawings to lead into why a supervised method like LDA exists.

</details>

## Avoid Data Leakage

**Data leakage** happens when test data influences training. For scaling and PCA, it happens if you fit them on *all* the data before you split.

1. Split into train and test first.
2. Fit `StandardScaler` and `PCA` on the **training** data only.
3. Apply those fitted transforms to the test data.

In cross-validation, do this inside every fold, and report the mean and spread across folds.

Also **scale first**: PCA is not scale-invariant, so a feature in large units will dominate otherwise.

**Discuss:** Why does fitting PCA on the test set make your score look better than it should?

<details><summary>Speaker notes</summary>

Ask students to trace what information flows from the test set into the model at each step. Listen for the phrase "seen the answers" and press for what exactly was seen. End with the habit: fit on train, transform on test, every time.

</details>

## Practical Tips

- **Scale, then PCA.**
- Pick $k$ with EVR or validation, and avoid over-compressing.
- Check for outliers. Robust scaling can help.
- Whiten with care, since tiny eigenvalues amplify noise.
- Fix random seeds, and report the mean and spread over cross-validation folds.
- Read the loadings to see which original features drive each PC.

**Do:** Pick a dataset you know. Which of these tips would matter most for it?

<details><summary>Speaker notes</summary>

Most real problems with PCA come from skipping scaling or leaking test data. If you remember only two of these tips, remember those two.

</details>

## Check Yourself

The covariance matrix of the centered data is:

[( )] $\frac{1}{n}\tilde{X}^\top\tilde{X}$
[(X)] $\frac{1}{n-1}\tilde{X}^\top\tilde{X}$
[( )] $\frac{1}{n}\tilde{X}\tilde{X}^\top$
[( )] $\tilde{X}^\top\tilde{X}$ with no divisor

The direction of most variance is:

[( )] the eigenvector with the smallest eigenvalue.
[(X)] the eigenvector with the largest eigenvalue.
[( )] the mean of the data.
[( )] the first column of $X$.

For the SVD $\tilde{X}=U\Sigma V^\top$, the principal directions are:

[( )] the columns of $U$.
[(X)] the columns of $V$.
[( )] the diagonal of $\Sigma$.
[( )] the rows of $\tilde{X}$.

Whitening scales each principal component by:

[( )] $\lambda_k$.
[( )] $\lambda_k^2$.
[(X)] $\lambda_k^{-1/2}$.
[( )] $\sigma_k$.

To avoid leakage, fit PCA on:

[( )] all the data, then split.
[(X)] the training split only, then transform the test split.
[( )] the test split only.
[( )] a random subset of the features.

<details><summary>Speaker notes</summary>

For the covariance divisor, ask why $n-1$ matters when the mean comes from the data. For whitening, ask what happens to a tiny eigenvalue.

</details>

## Summary

- PCA goes from centering to covariance to eigenvectors and eigenvalues.
- The Rayleigh quotient and Lagrange multipliers show why eigenvectors give maximum variance.
- PCA and SVD are the same thing, and Eckart-Young says truncating the SVD is the best low-rank fit.
- Fisher separability tells you when PCA helps discrimination.

**Do:** Open the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-pca-practice.md). Run the PCA notebook, then work through the Iris pipeline and the exercises.

<details><summary>Speaker notes</summary>

The practice deck takes everything here and runs it on real data: the Iris pipeline, the metrics, and the exercises. Do it before the assignment. Bring your questions on whichever of the three derivations felt shakiest.

</details>

## Exercises

1. Compute the covariance matrix and its eigenvalues for the three-sample example by hand, then check them with `np.linalg.eigh`.
   *You've succeeded when:* both eigenvalues are 2 and 0 and the eigenvectors match up to sign.
2. Project the three-sample example onto PC1 and confirm that PC2 carries no variance.
   *You've succeeded when:* the second score column is all zeros and the first column holds all the spread.
3. Run PCA on Iris with 1, 2 and 3 components and record the explained variance ratio.
   *You've succeeded when:* the total rises with each component and stays just below 1 with three of the four, and the first component carries the largest share.
4. Fit PCA on the training split only, transform the test split, and compare a classifier with and without PCA.
   *You've succeeded when:* the train and test scores both come from a scaler and PCA fitted on train, and you can say what changed.

## Reflection

**Personal:** A time a picture or a table looked simpler after you rotated it. What did the rotation hide?

**Technical:** When does dropping the smallest principal components remove signal instead of noise, and how would you notice?

**Societal:** PCA used to summarize people, such as a face or a credit profile. Who is harmed when the discarded directions carried the difference that mattered?

## Further Reading

These are optional. Use them after class if you want more depth.

- [scikit-learn, Decomposing signals in components: Principal component analysis (PCA)](https://scikit-learn.org/stable/modules/decomposition.html#pca)
