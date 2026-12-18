# Principal Component Analysis from Scratch, Fisher Separability, and Singular Value Decomposition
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

After class, the notebook, the Iris classification pipeline, the metrics and the exercises are in the [practice deck](liascript-pca-practice.md).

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

If many sensors track the same underlying thing, PC1 will capture that shared signal, and the leftover differences between sensors are mostly noise. That is the payoff: compress, denoise, visualize, and often improve a simple classifier downstream.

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

PC1 runs along the slanted line, and PC2 is perpendicular to it. Projecting onto PC1 keeps most of the information, because the points barely move away from that line.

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

The answer is C equals the matrix of all ones, one in every entry. Both features have variance 1, and they have covariance 1, which means they move together perfectly. So all the points lie on the line x equals y. Our goal is now to find the direction $w$ of largest variance.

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

Without the length constraint, you could make the variance as large as you like by making w longer. The constraint turns the question into a fair one: which direction, at a fixed length, gives the most spread? The next two slides show why the answer is an eigenvector.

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

Because no point moves off the line, there is no spread in the perpendicular direction. Large eigenvalues mean lots of structure along that axis. In noisy, redundant data, the top eigenvectors capture the shared, stable structure and the low-variance directions are mostly noise.

</details>

## A Second Example: Two Directions of Variance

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

PC1 is the diagonal, with more variance. PC2 is the anti-diagonal, with less. PCA *rotates* the axes to match.

**Do:** Check $C_{11}$: add up the squares of the first column and divide by 5.

<details><summary>Speaker notes</summary>

The first column squares to 4, 0, 1, 1, 4 and 0, which adds up to 10, and 10 over 5 is 2. Both directions matter here, but not equally: 2.4 against 1.6. That is a case where dropping PC2 would lose real information, unlike the last example.

</details>

## Deriving PCA with a Lagrange Multiplier

We maximize $w^\top C w$ subject to $\|w\|=1$. Set up

$$
\mathcal{L}(w,\alpha)=w^\top C w-\alpha(w^\top w-1).
$$

Setting the gradient to zero gives

$$
\nabla_w\mathcal{L}=2Cw-2\alpha w=0 \Rightarrow Cw=\alpha w.
$$

So $w$ must be an **eigenvector** of $C$, and the multiplier $\alpha$ is the eigenvalue, the variance along $w$. The largest eigenvalue gives PC1. Each next PC is the next eigenvector, orthogonal to the earlier ones.

**Discuss:** What does the constraint $w^\top w = 1$ do to the problem? What happens without it?

<details><summary>Speaker notes</summary>

Subject to unit length, the best direction to aim is an axis of the covariance ellipsoid, and the longest axis has the most variance. The Lagrange multiplier is a technique for optimizing under a constraint. You do not need to rederive it, but you should be able to say why the answer is an eigenvector.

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

With n equal to 3, we divide by 2: lambda one is 4 over 2, which is 2, and lambda two is 0. That matches what we found with the covariance matrix. The geometric picture: the SVD says any matrix is a rotation, then a scaling, then another rotation. A step-by-step SVD of this same example is in the practice deck.

</details>

## Choosing the Number of Components

- **Scree plot:** plot $\lambda_k$ against $k$ and look for the elbow.
- **EVR threshold:** take the smallest $k$ with $\sum_{j\le k} \lambda_j / \sum_j \lambda_j \ge \tau$, for example 0.95.
- **Validation:** pick the $k$ that gives the best downstream score, such as macro F1.

**Whitening** rescales the scores so each PC has unit variance: $Z_\text{white}=Z\Lambda_k^{-1/2}$. The features become uncorrelated with covariance near $I$. But it amplifies noise when an eigenvalue is tiny.

**Do:** The eigenvalues are $[4, 1]$. What do you divide each PC by to whiten it?

<details><summary>Speaker notes</summary>

You divide by the square roots, 2 and 1, so both axes end up with unit variance. Whitening is useful for methods that assume round clouds, but be careful: a tiny eigenvalue is mostly noise, and dividing by it blows that noise up.

</details>

## PCA as Best Low-Rank Reconstruction

PCA also gives the best rank-$k$ approximation of $\tilde{X}$. If $\tilde{X}=U\Sigma V^\top$, keep the top $k$ singular values: $\hat{X}=U_k\Sigma_k V_k^\top$.

**Eckart-Young theorem:** among all rank-$k$ matrices, this $\hat{X}$ minimizes $\|\tilde{X}-\hat{X}\|_F$.

The total "energy" is $\|\tilde{X}\|_F^2=\sum_i \sigma_i^2 = (n-1)\sum_j\lambda_j$, so keeping the top singular values keeps the largest share of the variance.

**Discuss:** If $\Sigma = \text{diag}(5, 2, 1)$, what share of the energy does a rank-1 approximation keep?

<details><summary>Speaker notes</summary>

The energies are 25, 4 and 1, which total 30, so rank 1 keeps 25 over 30, about 83 percent. This is image compression in disguise. Keep the big singular values, throw away the small ones, and the picture still looks fine.

</details>

## PCA from Scratch in Code

```python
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

Two long, thin classes lying side by side, with the gap between them perpendicular to the long axis. PC1 runs along the length, so both classes project onto the same range. The direction that separates them has small variance, so PCA throws it away. That is exactly the case where LDA does better.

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

The test data helped choose the axes, so the model has already seen some of what it will be graded on. The score then overstates how well it will do on new data. Fit on train, transform on test, every time.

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

## Summary

- PCA goes from centering to covariance to eigenvectors and eigenvalues.
- The Rayleigh quotient and Lagrange multipliers show why eigenvectors give maximum variance.
- PCA and SVD are the same thing, and Eckart-Young says truncating the SVD is the best low-rank fit.
- Fisher separability tells you when PCA helps discrimination.

**Do:** Open the [practice deck](liascript-pca-practice.md). Run the PCA notebook, then work through the Iris pipeline and the exercises.

<details><summary>Speaker notes</summary>

The practice deck takes everything here and runs it on real data: the Iris pipeline, the metrics, and the exercises. Do it before the assignment. Bring your questions on whichever of the three derivations felt shakiest.

</details>

## Further Reading

These are optional. Use them after class if you want more depth.

- [Karpathy, Zero to Hero, Lecture 4 Notebook: Activations, Gradients, and BatchNorm](https://ipynb.js.org/?url=https%3A%2F%2Fraw.githubusercontent.com%2Fkarpathy%2Fnn-zero-to-hero%2Frefs%2Fheads%2Fmaster%2Flectures%2Fmakemore%2Fmakemore_part3_bn.ipynb)
- [Karpathy, Zero to Hero, Lecture 5 Notebook: Manual Backpropagation](https://ipynb.js.org/?url=https%3A%2F%2Fraw.githubusercontent.com%2Fkarpathy%2Fnn-zero-to-hero%2Frefs%2Fheads%2Fmaster%2Flectures%2Fmakemore%2Fmakemore_part4_backprop.ipynb)
