<!--
author:   William M. Mongan
language: en
narrator: US English Male

comment: Render with https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-unsupervised.md

import: https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md

link:   https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-4
        https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap

-->

# K-Means Clustering and Nearest Neighbors: From Scratch to scikit-learn

We find structure in unlabeled data with **K-Means**, then classify labeled data with **nearest centroids** and **k-nearest neighbors (k-NN)**. We build each from geometry, then in vectorized NumPy, then check it against `scikit-learn`.

**By the end of today you can:**

- Explain K-Means as minimizing within-cluster squared distance, and run Lloyd's algorithm by hand
- Compute all point-to-centroid distances without a Python loop
- Initialize K-Means with k-means++ and say why it helps
- Classify with nearest centroid and k-NN
- Choose $K$ and $k$ with the elbow method, the silhouette score and cross-validation

**Roles:** one driver runs the notebook, one recorder keeps the cluster table, one checker recomputes one distance on paper, and one reporter shares one disagreement. Rotate every section.

**Today's Plan**

1. K-Means: the objective and Lloyd's algorithm.
2. All point-to-centroid distances without a Python loop.
3. K-Means from scratch, then scikit-learn.
4. k-means++ and the nearest-centroid classifier.
5. k-NN, then choosing $K$ and $k$.

<details><summary>Speaker notes</summary>

Three methods today, one thread: closeness. K-Means groups points that are close. Nearest centroid and k-NN label a new point by what it is close to. The code is short, but the skill we are really building is thinking in arrays instead of loops, which is the NumPy broadcasting slide.

</details>

## Clustering: Finding Structure Without Labels

Before we classify, we often need to **find structure** in unlabeled data. That is **clustering**: group points that are *similar*.

Similarity is usually measured by **distance**: Euclidean, Manhattan, cosine and others. K-Means looks for *compact*, roughly round clusters.

**Discuss:** Sketch 12 points in 2D that form three clear groups. Where would you draw the circles?

<details><summary>Speaker notes</summary>

You did this by eye in a second, and that is the point: clustering automates what your eye does on a plot. The hard part is that with 50 features you cannot plot it, so we need a precise rule. The rule is the objective on the next slide.

</details>

## The K-Means Objective

Partition $n$ points $\{x_1, \dots, x_n\}$ into $K$ clusters $C_1, \dots, C_K$ with centroids $\mu_1, \dots, \mu_K$. Minimize the **within-cluster sum of squares (WCSS)**:

$$
\min_{C_1, \dots, C_K, \mu_1, \dots, \mu_K} \sum_{k=1}^K \sum_{x_i \in C_k} \|x_i - \mu_k\|^2.
$$

Each term is how far a point sits from its cluster's mean.

**Discuss:** Why can we not minimize WCSS by just choosing $K = n$?

<details><summary>Speaker notes</summary>

Have students try the extreme case on a small example before anyone answers. Ask what the objective rewards and what it cannot see. Promise to return to choosing K at the end of the lesson.

</details>

## Lloyd's Algorithm

1. **Initialize:** pick $K$ starting centroids, randomly or with k-means++.
2. **Assign:** give each $x_i$ to its nearest centroid:
   $C_k = \{x_i : \|x_i - \mu_k\|^2 \le \|x_i - \mu_j\|^2, \; \forall j\}$
3. **Update:** move each centroid to the mean of its cluster:
   $\mu_k = \frac{1}{|C_k|} \sum_{x_i \in C_k} x_i$
4. **Repeat** until the assignments stop changing.

Each iteration lowers the objective, so the algorithm converges to a **local minimum**.

**Do:** With your team, run two iterations by hand on the points 1, 2, 3, 10, 11, 12 with $K=2$ and starting centroids 1 and 2.

<details><summary>Speaker notes</summary>

Give teams about five minutes. Have them write the assignment and the new centroids after each pass in a small table. Watch for ties and for updating centroids before all points are assigned. Check each team's table against the stopping rule: ask how they know it is time to stop. Ask whether the starting centroids were a good choice, and what they say about the first assignment step.

</details>

## Distances Without Loops

We need the distance from every point to every centroid. Loops work but are slow, $O(n \times k \times f)$ in Python:

```python
def pairwise_sq_dists_loops(X, centers):
    n, f = X.shape
    k = centers.shape[0]
    D = np.zeros((n, k))
    for i in range(n):
        for j in range(k):
            D[i, j] = np.sum((X[i] - centers[j])**2)
    return D
```

NumPy **broadcasting** does it in one line. Give the arrays compatible shapes and NumPy expands them for you:

```python
import numpy as np

# X: (n, f), centers: (k, f)
# Pairwise squared Euclidean distances: D: (n, k)
D = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
```

- `X[:, None, :]` has shape `(n, 1, f)`
- `centers[None, :, :]` has shape `(1, k, f)`
- Subtracting gives `(n, k, f)`: all pairwise differences
- Squaring and summing over the feature axis (`axis=2`) gives `(n, k)`

**Discuss:** What would go wrong if we summed over `axis=1` instead?

<details><summary>Speaker notes</summary>

Have students print `.shape` of each intermediate step to find which axis is which. Listen for answers that name the shape of the output instead of its meaning. Ask what each entry of the result would represent. Mention that the loop version and the one-liner give the same answer, and the one-liner runs in optimized C.

</details>

## A Small Example

Distances from 3 points to 2 centroids, in 2D:

<!-- run: id=cs477-liascript-unsupervised-1 viz=env -->
```python
import numpy as np

X = np.array([
    [1., 2.],   # point 0
    [3., 4.],   # point 1
    [5., 6.]    # point 2
])  # shape (3, 2) -> n=3, f=2

centers = np.array([
    [0., 0.],   # centroid A
    [1., 1.]    # centroid B
])  # shape (2, 2) -> k=2, f=2

D = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
print(D)
# Expected:
# [
#   [(1-0)^2 + (2-0)^2,  (1-1)^2 + (2-1)^2],   # point 0 to A, B
#   [(3-0)^2 + (4-0)^2,  (3-1)^2 + (4-1)^2],   # point 1 to A, B
#   [(5-0)^2 + (6-0)^2,  (5-1)^2 + (6-1)^2]    # point 2 to A, B
# ]
# → [[ 5.,  1.],
#    [25., 13.],
#    [61., 41.]]
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-unsupervised-1) <!-- code-viz link -->

**Discuss:** Without running it, which centroid is closest to point 0? To point 2?

**Do:** Run it and check row 0 by hand.

<details><summary>Speaker notes</summary>

Have students answer the Discuss by eye on the plotted points, then check with the code. Watch for students who compare coordinates instead of distances. When they check row 0, ask them to say which number is which squared difference. Make sure they can read the printed matrix as one row per point and one column per centroid.

</details>

## A Memory-Saving Alternative

For very large $n$ and $k$, the `(n, k, f)` array gets big. Use the identity $\|x - c\|^2 = \|x\|^2 + \|c\|^2 - 2\, x\cdot c$ to avoid building it:

```python
# X: (n, f), centers: (k, f)
X_sq = (X**2).sum(axis=1, keepdims=True)          # (n, 1)
C_sq = (centers**2).sum(axis=1, keepdims=True).T  # (1, k)
XC   = X @ centers.T                               # (n, k)
D_id = X_sq + C_sq - 2 * XC                        # (n, k)
```

`D_id` equals `D` up to floating-point error. Either one gives the labels for the assignment step:

```python
labels = np.argmin(D, axis=1)     # broadcasting version
# or
labels = np.argmin(D_id, axis=1)  # identity version
```

**Do:** Run the identity version on the small example. Does it match `D`?

<details><summary>Speaker notes</summary>

Let students run it and compare before you say anything. Ask them to check shapes, and how they would compare two float arrays (`np.allclose` rather than `==`). Then discuss the trade: one big three-dimensional array against a matrix multiply. For small examples either form works, so use the clearer broadcasting version until memory becomes a problem.

</details>

## K-Means from Scratch

```python
def kmeans_from_scratch(X, K, n_iters=100):
    n, f = X.shape
    # Random initialization
    idx = np.random.choice(n, K, replace=False)
    centers = X[idx]

    for _ in range(n_iters):
        # Assign each point to the nearest centroid
        D = ((X[:, None, :] - centers[None, :, :])**2).sum(axis=2)
        labels = np.argmin(D, axis=1)

        # Recompute centroids
        new_centers = np.array([X[labels == k].mean(axis=0) for k in range(K)])

        # Stop if converged
        if np.allclose(centers, new_centers):
            break
        centers = new_centers

    return centers, labels
```

**Discuss:** Match each of Lloyd's four steps to a line or block of this function. What happens if a cluster ends up empty?

<details><summary>Speaker notes</summary>

Have teams annotate the code with the four steps first. Then ask them to trace what the code does when one label never appears. Real implementations handle that case, which is one reason to prefer the library version in practice. Remind them that each iteration lowers WCSS, which is why the loop can stop once the centroids stop moving.

</details>

## K-Means in scikit-learn

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler

wine = load_wine()
X_wine = StandardScaler().fit_transform(wine.data[:, :2])  # alcohol, malic acid

km = KMeans(n_clusters=3, n_init=10, max_iter=300, tol=1e-4, random_state=42)
km.fit(X_wine)
labels = km.labels_
centers = km.cluster_centers_
print("cluster sizes:", np.bincount(labels))
print("centers (scaled):", centers)
```

- `n_init=10` runs 10 random starts and keeps the one with the lowest WCSS.
- `max_iter` caps the number of Lloyd iterations.
- `tol` stops early once the centroids barely move.

**Do:** Cluster the two-feature Wine data (scaled) with `K=3` and plot the clusters beside the true wine types. K-Means never sees the labels, so how close do the clusters come?

<details><summary>Speaker notes</summary>

Remind students to scale the features first. Have them compare their plots with a neighbor's before discussing. Ask what K-Means can and cannot know about the labels, and what a match or a mismatch would tell them about the features. Listen for students who treat agreement as proof that the clusters are correct.

</details>

## K-Means++ Initialization

Random starts can give a bad local minimum or lopsided clusters. **K-Means++** spreads the starting centroids out:

1. Pick the first centroid uniformly at random.
2. For each remaining centroid, compute $D(x)$, the distance to the nearest centroid chosen so far. Pick the next one with probability $P(x_i) = \frac{D(x_i)^2}{\sum_j D(x_j)^2}$.
3. Then run Lloyd's algorithm as usual.

Far-away points are more likely to be chosen, so the starting centroids end up well separated. The expected WCSS is within $O(\log K)$ of the best possible before any iteration.

```python
import numpy as np

def kmeans_plusplus_init(X, K, random_state=None):
    rng = np.random.default_rng(random_state)
    n = X.shape[0]

    # Step 1: Choose first centroid uniformly at random
    centroids = [X[rng.choice(n)]]

    # Step 2: Select remaining centroids
    for _ in range(1, K):
        # Compute squared distances to nearest existing centroid
        D_sq = np.min(((X[:, None, :] - np.array(centroids)[None, :, :])**2).sum(axis=2), axis=1)
        # Choose new centroid with probability proportional to distance squared
        probs = D_sq / D_sq.sum()
        new_idx = rng.choice(n, p=probs)
        centroids.append(X[new_idx])

    return np.array(centroids)
```

In scikit-learn this is the default: `KMeans(init='k-means++', n_clusters=K, random_state=42)`.

**Discuss:** Why square the distance in the probability? What would plain $D(x)$ change?

<details><summary>Speaker notes</summary>

Have students try two points, one near and one far, and compute the probability both ways before discussing. Ask what happens to the odds of picking the far point in each case. Mention that the squared version is the one with the log K guarantee. In practice k-means++ means fewer iterations and more repeatable clusters.

</details>

## Nearest-Centroid Classification

Once we have centroids, we can label a **new sample** by its nearest centroid:

```python
x_new = np.array([[13.0, 5.0]])
D = ((x_new[:, None, :] - centers[None, :, :])**2).sum(axis=2)
nearest = np.argmin(D, axis=1)
```

It is simple, fast and easy to interpret. It works well when classes are compact and round, and fails when class boundaries are irregular.

**Discuss:** Draw two classes where nearest centroid fails. What shape did you draw?

<details><summary>Speaker notes</summary>

Have students draw first, then swap drawings and mark where the centroids would land. Ask where the boundary would fall and what shape it must have. Collect two or three different drawings on the board. Listen for drawings that fail only because of overlap, since those do not show a limit of the method.

</details>

## k-Nearest Neighbors

For a query point $x$, find its $k$ closest **training samples** (not centroids) and let them **vote**:

1. Compute the distance from $x$ to every training point.
2. Take the $k$ smallest.
3. Predict the majority label among them.

```python
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)
```

k-NN is **instance-based**: it keeps every training point, so its boundaries bend to fit the data. It needs no training step, but prediction is slow on big data, and it is sensitive to feature scaling and irrelevant features.

**Discuss:** Why does feature scaling matter so much to a method built only on distance?

<details><summary>Speaker notes</summary>

Ask students to compute the distance between two points in which one feature is in thousands and one is in fractions, and see which one decides. Listen for answers that talk about accuracy instead of distance. Then ask about irrelevant features, which hurt for a related reason.

</details>

## Comparing the Three

| Aspect | K-Means | Nearest Centroid | k-NN |
|---------|----------|------------------|------|
| Type | Unsupervised | Supervised (prototype) | Supervised (instance) |
| Stores | Only centroids | Centroids from labeled data | All training points |
| Decision boundary | Linear (Voronoi cells) | Linear | Nonlinear |
| Prediction speed | Fast | Very fast | Slower, $O(n)$ |
| Irregular shapes | No | No | Yes |
| Needs labels | No | Yes | Yes |

**Do:** For each row, say which method is the best choice and why. Which row is the trade-off between speed and flexibility?

<details><summary>Speaker notes</summary>

Have teams fill in a choice for each row and defend one of them. Ask which two rows pull in opposite directions. Close with the habit: pick the simplest method that fits the data, and check it on held-out data.

</details>

## Choosing K and k

**K in K-Means:**

- **Elbow method:** plot WCSS against $K$ and look for the bend.
- **Silhouette score:** compares how close a point is to its own cluster against the nearest other one.

**k in k-NN:**

- Small $k$ is sensitive to noise and overfits.
- Large $k$ gives a smoother boundary and underfits.
- Pick it with **cross-validation**.

**Do:** On the Wine data, plot WCSS for $K = 1, \dots, 8$ and mark the elbow.

<details><summary>Speaker notes</summary>

WCSS always decreases as K goes up, so we look for where the improvement slows, the elbow. It is a judgment call, which is why the silhouette score is a useful second opinion. For k-NN, cross-validation measures how each k does on data the model has not seen.

</details>

## Summary and Exercises

- K-Means minimizes within-cluster distance by alternating assign and update steps.
- Broadcasting computes all pairwise distances without loops.
- scikit-learn gives robust, optimized versions of each.
- Nearest centroid and k-NN both classify by closeness. One stores prototypes, the other stores every instance.

**Do:**

1. Implement K-Means with your own convergence criterion.
   *You've succeeded when:* your loop stops without a fixed iteration count and the centroids stop moving.
2. Compare K-Means clusters with the true labels on Iris or Wine.
   *You've succeeded when:* you print the cluster sizes beside the true class counts and can say where they agree and where they do not.
3. Compare nearest centroid with k-NN and plot the decision boundaries.
   *You've succeeded when:* the nearest-centroid boundary is straight and the k-NN boundary bends, and you can say why.
4. Try feature scaling and other distance metrics, such as Manhattan.
   *You've succeeded when:* scaling changes the cluster memberships and you can say which feature drove the change.
5. Implement weighted k-NN, weighting by inverse distance.
   *You've succeeded when:* a close neighbour counts for more than a far one and the accuracy changes on your data.

<details><summary>Speaker notes</summary>

Pick at least exercises 2 and 3 before the next class. Comparing against the true labels is the quickest way to find out whether the clusters mean anything. If you get stuck, bring your plot and we will look at it together.

</details>

## Check Yourself

K-Means minimizes:

[( )] the distance between clusters.
[(X)] the within-cluster sum of squared distances.
[( )] the number of clusters.
[( )] the silhouette score.

The one-line broadcasting distance `((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)` returns an array of shape:

[( )] `(n, f)`
[(X)] `(n, k)`
[( )] `(k, f)`
[( )] `(n, k, f)`

k-means++ helps because:

[( )] it never starts two centroids near each other.
[(X)] it spreads the starting centroids so the run is less likely to hit a bad local minimum.
[( )] it removes the need for scaling.
[( )] it changes the distance metric.

k-NN is instance-based, which means:

[( )] it stores only the class means.
[(X)] it keeps every training point and predicts from the nearest ones.
[( )] it trains a decision tree first.
[( )] it needs no distance metric.

<details><summary>Speaker notes</summary>

For the shape question, have them print `.shape` on each intermediate array. For the k-NN question, ask what k-NN would need to store.

</details>

## Reflection

**Personal:** A time your eye grouped a scatter plot into clusters. What made one grouping look obvious and another not?

**Technical:** K-Means never sees the labels. When is agreement with the true labels evidence of a good feature set, and when is it a coincidence?

**Societal:** Customer or student data clustered into groups. Who can be harmed when a cluster is treated as a fixed type of person?
