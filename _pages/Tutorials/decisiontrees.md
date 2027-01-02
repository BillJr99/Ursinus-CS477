---
layout: textbook
permalink: /Tutorials/DecisionTrees
title: 'CS477: Decision Trees, Entropy and Information Gain'
info:
  coursenum: CS477
  purpose: "To compute an information gain by hand on the tennis data, build the same tree in scikit-learn, and use a validation curve to choose a pruning depth."
  eyebrow: "Tutorial"
tags:
- machine-learning
- decision-trees
- entropy
- pruning
---
## About This Tutorial

A decision tree asks the most informative question first. This tutorial computes
one split by hand on the classic play-tennis data, then builds the same kind of
tree in scikit-learn and prunes it with a validation curve. The by-hand work
shows what the numbers in the library output mean.

## Key Concepts

| Term | Plain-English Definition | Example |
|---|---|---|
| **Entropy** | The impurity of a node, $$-\sum p_i \log_2 p_i$$ | A 50/50 node has 1 bit |
| **Gini impurity** | $$1 - \sum p_i^2$$, the chance of mislabeling a random draw | A 50/50 node has Gini 0.5 |
| **Information gain** | Parent impurity minus the weighted child impurity | Outlook: 0.940 minus 0.693 |
| **Pre-pruning** | Stop early with `max_depth` or `min_samples_leaf` | `max_depth=3` |
| **Post-pruning** | Grow, then cut branches that do not help on validation data | Cost-complexity pruning |

## Part I: One Split by Hand

The play-tennis data has 14 days: 9 play, 5 do not. Split on **Outlook**.

| Outlook | Play | Not | Total |
|---|---|---|---|
| Sunny | 2 | 3 | 5 |
| Overcast | 4 | 0 | 4 |
| Rainy | 3 | 2 | 5 |
| **All** | **9** | **5** | **14** |

1. **Parent entropy.** $$p = 9/14$$ and $$1-p = 5/14$$:
   $$H = -(0.643\log_2 0.643 + 0.357\log_2 0.357) = 0.410 + 0.530 = 0.940$$ bits.
2. **Child entropies.**
   - Sunny (2 play, 3 not): $$H = -(0.4\log_2 0.4 + 0.6\log_2 0.6) = 0.529 + 0.442 = 0.971$$.
   - Overcast (4 play, 0 not): $$H = 0$$, a pure node.
   - Rainy (3 play, 2 not): $$H = 0.971$$.
3. **Weighted average.**
   $$H(\text{after}) = \frac{5}{14}(0.971) + \frac{4}{14}(0) + \frac{5}{14}(0.971) = 0.693$$ bits.
4. **Information gain.**
   $$IG(\text{Outlook}) = 0.940 - 0.693 = 0.247$$ bits.

The Overcast child is pure, so 4 of the 14 days need no further question. That is where most of this gain comes from.

<details markdown="1">
<summary>Check the Sunny entropy</summary>

$$-\frac{2}{5}\log_2\frac{2}{5} - \frac{3}{5}\log_2\frac{3}{5} = -0.4(-1.322) - 0.6(-0.737) = 0.529 + 0.442 = 0.971$$ bits.
</details>

## Part II: The Same Tree in Code

The tennis labels are encoded by hand so the tree can be printed and read.

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text

# Outlook: 0 Sunny, 1 Overcast, 2 Rain;  Temperature: 0 Cool, 1 Hot, 2 Mild
# Humidity: 0 High, 1 Normal;  Wind: 0 Weak, 1 Strong
X = np.array([
    [0,1,0,0],[0,1,0,1],[1,1,0,0],[2,2,0,0],[2,0,1,0],[2,0,1,1],
    [1,0,1,1],[0,2,0,0],[0,0,1,0],[2,2,1,0],[0,2,1,1],[1,2,0,1],
    [1,1,1,0],[2,2,0,1],
])
y = np.array([0,0,1,1,1,0,1,0,1,1,1,1,1,0])  # 1 = play
names = ["Outlook", "Temperature", "Humidity", "Wind"]

tree = DecisionTreeClassifier(criterion="entropy", random_state=0).fit(X, y)
print(export_text(tree, feature_names=names))
```

Real output:

```
|--- Humidity <= 0.50
|   |--- Outlook <= 0.50
|   |   |--- class: 0
|   |--- Outlook >  0.50
|   |   |--- Outlook <= 1.50
|   |   |   |--- class: 1
|   |   |--- Outlook >  1.50
|   |   |   |--- Wind <= 0.50
|   |   |   |   |--- class: 1
|   |   |   |--- Wind >  0.50
|   |   |   |   |--- class: 0
|--- Humidity >  0.50
|   |--- Wind <= 0.50
|   |   |--- class: 1
|   |--- Wind >  0.50
|   |   |--- Outlook <= 1.50
|   |   |   |--- class: 1
|   |   |--- Outlook >  1.50
|   |   |   |--- class: 0
```

The library puts **Humidity** at the root, not Outlook. The reason is the split
shape. The 0.247 gain above is for a **three-way** split on Outlook (Sunny,
Overcast, Rainy), which is what ID3 would do. CART, the algorithm scikit-learn
uses, asks only **binary** questions of the form "is this feature at most some
value?". For Outlook the best binary cut ("Sunny vs not Sunny") gains about
0.102, while the binary cut on Humidity ("High vs Normal") gains 0.151, so Humidity
wins the root. The by-hand work and the library agree once the split shape is
accounted for.

<details markdown="1">
<summary>Where the 0.102 comes from</summary>

Outlook $$\le 0$$ is Sunny (2 play, 3 not), the rest is 7 play, 2 not.
$$H(\text{Sunny}) = 0.971$$ and $$H(\text{rest}) = 0.764$$, so the weighted child
entropy is $$\frac{5}{14}(0.971) + \frac{9}{14}(0.764) = 0.838$$ and the gain is
$$0.940 - 0.838 = 0.102$$.
</details>

## Part III: Pruning with a Validation Curve

A fully grown tree can memorize the training data. Choose the depth on held-out
data, not on training accuracy.

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score

X, y = make_classification(n_samples=400, n_features=8, n_informative=4,
                           random_state=0)
for depth in [1, 2, 3, 5, 8, None]:
    t = DecisionTreeClassifier(max_depth=depth, random_state=0)
    score = cross_val_score(t, X, y, cv=5, scoring="accuracy").mean()
    print(f"depth={str(depth):>4}  cv accuracy={score:.3f}")
```

Real output on this seed:

```
depth=   1  cv accuracy=0.603
depth=   2  cv accuracy=0.672
depth=   3  cv accuracy=0.790
depth=   5  cv accuracy=0.807
depth=   8  cv accuracy=0.800
depth=None  cv accuracy=0.810
```

The curve rises to depth 5 and then flattens. The unlimited tree scores only 0.003
higher, so depth 5 is a good choice: it is simpler to read and about as accurate.

## Try It Yourself

1. Change `criterion` from `"entropy"` to `"gini"` and compare the printed tree.
   Does the root split change?
2. Compute the Gini gain of the Outlook split by hand and compare it with the
   entropy gain.
3. Add `min_samples_leaf=4` and print the tree. How many leaves do you get?

<details markdown="1">
<summary>Answers</summary>

1. No. Both criteria put Humidity at the root and give a tree with 7 leaves.
2. The parent Gini is $$1 - (9/14)^2 - (5/14)^2 = 0.459$$. Sunny is $$1 - (2/5)^2 - (3/5)^2 = 0.48$$, Overcast is $$0$$
   and Rainy is $$0.48$$. The weighted Gini is $$\frac{5}{14}(0.48) + \frac{4}{14}(0) + \frac{5}{14}(0.48) = 0.343$$, so
   the gain is $$0.459 - 0.343 = 0.116$$. The number differs from the entropy gain of 0.247 because the two measures use
   different scales. Compare gains only within one measure.
3. Two leaves. The tree asks only about Humidity, because every further split would leave a leaf with fewer than 4 days.
</details>

## Further Reading

- [scikit-learn, Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
- [Mitchell, Machine Learning, Chapter 3 (PDF)](https://www.cs.cmu.edu/~tom/files/mlbook.pdf)
