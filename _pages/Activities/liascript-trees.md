# Decision Trees: Entropy, Information Gain, Pruning, and Random Forests
<!--
author:   William M. Mongan
language: en
narrator: US English Male
comment:  Render via https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-trees.md
import:   https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md
link:     https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-5
           https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap
-->


# Decision Trees: Entropy, Information Gain, Pruning, and Random Forests

A **decision tree** learns by asking the most informative question first, like a good game of Twenty Questions. Trees are fast, usually accurate, and rare among ML models: you can print the learned model and argue with it.

**By the end of today you can:**

- Compute entropy and Gini impurity for a node
- Work out the information gain of one split by hand
- Explain why a fully grown tree overfits, and two ways to prune
- Explain what a random forest averages, and why it restricts features at each split

<details><summary>Speaker notes</summary>

This is our first full machine learning model. Last time we learned the vocabulary: examples, features, labels, and the split between training and test data. Today we use all of it. The idea is simple, and the arithmetic is the part to practice, so we will do one split completely by hand.

</details>

## Twenty Questions with Data

You are guessing an animal. Do you open with "Is it a platypus?" No. You ask "Is it bigger than a breadbox?" because either answer cuts the possibilities roughly in half.

A tree learner plays the same game against a dataset:

1. Consider every question it could ask ("humidity high?", "income > \$50k?").
2. Measure how much each question reduces uncertainty about the label.
3. Ask the best one and split the data on the answer.
4. Repeat on each branch until the answers are (nearly) certain.

Uncertainty is measured by **entropy**. The reduction is **information gain**.

**Discuss:** Why is a good first question one whose answer splits the possibilities roughly in half?

**Do:** Pick an animal and have your teammate guess it in as few yes or no questions as they can. Count the questions.

<details><summary>Speaker notes</summary>

Each good question removes about half of what is left, so twenty questions can separate about a million things. A bad question, like "is it a platypus," usually gets a no and learns almost nothing. The tree learner is doing exactly this, but it measures "about half" with a formula.

</details>

## Entropy: Measuring Impurity

For a node whose examples have class proportions $p_1, \dots, p_k$:

$$ H = -\sum_{i=1}^{k} p_i \log_2 p_i \qquad \text{(bits)} $$

| Mix at node | $H$ | Reading |
|---|---|---|
| 8 yes / 0 no | $0$ bits | pure, nothing left to learn |
| 6 yes / 2 no | $0.811$ bits | mostly predictable |
| 4 yes / 4 no | $1$ bit | maximally impure, a coin flip |

Check the middle row:

1. $p_{\text{yes}} = 6/8 = 0.75$ and $p_{\text{no}} = 2/8 = 0.25$.
2. $H = -(0.75 \log_2 0.75 + 0.25 \log_2 0.25)$.
3. $\log_2 0.75 \approx -0.415$ and $\log_2 0.25 = -2$.
4. $H = -(0.75 \times -0.415 + 0.25 \times -2) = 0.311 + 0.5 = 0.811$ bits.

**Discuss:** Why is entropy 0 for a pure node and largest for a 50/50 node?

**Do:** Compute the entropy of a 2 yes / 6 no node. Is it the same as 6 yes / 2 no? Why?

<details><summary>Speaker notes</summary>

It is the same, 0.811 bits, because the formula only cares about how mixed the node is, not which class is in the majority. Think of entropy as the number of yes or no questions you still expect to need. A pure node needs none. A coin flip needs one.

</details>

## One Split, Fully by Hand

**Data:** 14 days, label is *play tennis?* (9 Yes, 5 No). Candidate question: split on **Humidity**.

| Humidity | Yes | No | Total |
|---|---|---|---|
| High | 3 | 4 | 7 |
| Normal | 6 | 1 | 7 |
| **All** | **9** | **5** | **14** |

1. **Parent entropy.** $p_{\text{yes}} = 9/14 \approx 0.643$ and $p_{\text{no}} = 5/14 \approx 0.357$. With $\log_2 0.643 \approx -0.637$ and $\log_2 0.357 \approx -1.485$: $H = 0.410 + 0.530 = 0.940$ bits.
2. **Child entropies.**
   - High (3 Yes, 4 No): $H = 0.524 + 0.461 = 0.985$ bits. Nearly a coin flip.
   - Normal (6 Yes, 1 No): $H = 0.190 + 0.401 = 0.592$ bits. Much purer.
3. **Weighted average.** Each child holds $7/14 = 0.5$ of the data: $H(\text{after}) = 0.5 \times 0.985 + 0.5 \times 0.592 = 0.789$ bits.
4. **Information gain.**

$$ IG(\text{Humidity}) = 0.940 - 0.789 = \mathbf{0.151} \text{ bits.} $$

**Discuss:** Which child is better for the model, High or Normal, and how does the weighted average account for that?

**Do:** Redo step 2 for the High child, showing each logarithm. Your teammate checks each number.

<details><summary>Speaker notes</summary>

The learner repeats this for every candidate feature and greedily picks the biggest gain. On the full tennis dataset, Outlook wins with a gain of about 0.247, so it becomes the root. Humidity then shows up lower down, but only inside the Sunny branch. The tree tailors its second question to the answer of the first. Take this one slowly: most mistakes are in the logarithms.

</details>

## Gini Impurity: The Practical Cousin

CART-style trees, including scikit-learn's default, use **Gini impurity** instead of entropy:

$$ G = 1 - \sum_i p_i^2 $$

For the same 6 yes / 2 no node: $G = 1 - (0.75^2 + 0.25^2) = 1 - 0.625 = 0.375$.

Gini is the chance of mislabeling a random example if you label it by drawing from the node's mix. It almost always picks the same splits as entropy, and it skips the logarithms, so it is faster. For a continuous feature, the learner tries questions like $x_j \le t$ at cut points between sorted values.

**Discuss:** What is Gini for a pure node? For a 4 yes / 4 no node?

**Do:** Compute both, then compare with the entropy table.

<details><summary>Speaker notes</summary>

Pure is 0. A 50/50 node is 1 minus a quarter plus a quarter, which is 0.5. Same shape as entropy: zero when pure and highest at an even mix. Because it avoids logs it is cheaper, and that is why it is the default.

</details>

## Overfitting and Pruning

Grown until every leaf is pure, a tree makes a leaf for nearly every training example. Training accuracy is perfect and generalization is poor. This is a **high-variance** model: a small change in the data can give a very different tree.

Two remedies:

1. **Pre-pruning (early stopping):** cap `max_depth`, require `min_samples_leaf`, or demand a minimum gain before splitting.
2. **Post-pruning:** grow the full tree, then remove subtrees that do not help on a held-out **validation set**, or penalize the tree by $\alpha \times$ the number of leaves (cost-complexity pruning).

Either way, judge the result on data the tree never saw.

**Discuss:** Why does a tree with one leaf per training example fail on new data?

**Do:** Sketch training and test accuracy against tree depth. Mark where you would stop.

<details><summary>Speaker notes</summary>

This is the overfitting row from last time, now with a concrete cause. A deep tree memorizes the noise in the training set. Training accuracy climbs forever while test accuracy peaks and then drops. Pruning is how we stop near the peak. We will see it with numbers in two slides.

</details>

## Random Forests: A Crowd of Different Trees

If one deep tree overfits, average many different deep trees and their quirks cancel. A **random forest** creates the differences twice:

1. **Bagging:** each tree trains on a bootstrap sample, $n$ examples drawn *with replacement*.
2. **Feature subsampling:** at every split, only a random subset of features (typically $\sqrt{d}$) can be asked about, so the trees cannot all lean on one dominant feature.
3. **Predict** by majority vote (classification) or by averaging (regression).

Averaging $T$ nearly independent estimators cuts the variance by roughly a factor of $T$. The forest loses the single tree's readability, but **feature importances**, the impurity each feature removes across the forest, give a useful summary.

**Discuss:** Why would averaging help less if all the trees were identical?

**Do:** On the board, draw three small trees trained on slightly different samples. Where do they disagree?

<details><summary>Speaker notes</summary>

Averaging helps only when the errors differ. If every tree made the same mistake, the average makes it too. That is why the forest forces differences with random samples and random features. Feature importances are a first look at the explainability questions we take up in the Explainable AI module.

</details>

## Run It: Trees vs. Forests

<!-- run: id=cs477-liascript-trees-1 viz=env -->
```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier

X, y = make_moons(n_samples=400, noise=0.3, random_state=477)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, random_state=477)

for depth in [1, 3, None]:
    t = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(Xtr, ytr)
    print(f"depth={str(depth):>4}: train={t.score(Xtr, ytr):.2f}  test={t.score(Xte, yte):.2f}")

rf = RandomForestClassifier(n_estimators=200, random_state=0).fit(Xtr, ytr)
print(f"forest    : train={rf.score(Xtr, ytr):.2f}  test={rf.score(Xte, yte):.2f}")

print(export_text(DecisionTreeClassifier(max_depth=2, random_state=0).fit(Xtr, ytr),
                  feature_names=["x1", "x2"]))
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-trees-1) <!-- code-viz link -->

**Discuss:** Before you run it, predict how training and test accuracy change as `max_depth` goes from 1 to 3 to `None`.

**Do:** Run it. Then read the printed `export_text` tree aloud as if-then rules.

<details><summary>Speaker notes</summary>

Expect these patterns. Fully grown, `depth=None`, gets 1.00 on training but the biggest gap to test, so overfitting shows up in two numbers. Depth 3 usually beats both extremes, which is pruning in miniature. The forest matches or beats the best single tree without us tuning the depth. With this seed you should see depth 3 at about 0.89 test and the forest at about 0.90.

</details>

## Trees Meet Their Linear Rivals

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/linear_logistic_regression_demo.ipynb)

This demo builds linear and logistic regression step by step on 2D data. Run it before week 7, with your tree goggles on:

- **Line-fitting cells:** a linear model draws one straight boundary. Where would a depth-1 tree (a *stump*) put its single axis-aligned split on the same data?
- **Logistic cells:** the probability changes smoothly across space. A tree gives a constant probability in each leaf, a staircase instead of a ramp.
- **Boundary plots:** trees carve axis-aligned regions and approximate a diagonal line with steps.

| | Linear/logistic | Decision tree |
|---|---|---|
| Boundary shape | one straight line or plane | axis-aligned staircase |
| Feature scaling needed? | yes (for gradient descent) | no |
| Interpretable? | weights | printed rules |
| Extrapolates smoothly? | yes (maybe too boldly) | no, constant outside the data range |

**Discuss:** Which model would you rather defend to a regulator, and why?

**Do:** Open the notebook and find one place where the two models would disagree.

<details><summary>Speaker notes</summary>

There is no dedicated tree notebook in the course collection yet, so the code on the last slide plus this comparison is today's lab. Machine Learning for Engineers, Chapter 4 on ensemble learning, in the schedule, continues the forest story.

</details>

## Check Yourself

[[MC]]
A node holds 4 positive and 4 negative examples. Its entropy is:
- ( ) 0 bits.
- ( ) 0.5 bits.
- (x) 1 bit.
- ( ) 2 bits.

[[MC]]
In the worked split, Humidity earned $IG = 0.151$ bits while Outlook earns $\approx 0.247$ bits on the same data. The learner should:
- (x) split on Outlook first, because greedy selection takes the largest information gain.
- ( ) split on Humidity first because its children are balanced in size.
- ( ) split on both simultaneously.
- ( ) always prefer binary features.

[[MC]]
Why do random forests randomly restrict the features available at each split?
- ( ) To make each tree train faster, nothing more.
- (x) To decorrelate the trees so their errors cancel when averaged.
- ( ) To guarantee each tree is unbiased.
- ( ) To prevent any feature from ever dominating predictions.

**Discuss:** Explain your answer to the third question to a teammate in one sentence.

<details><summary>Speaker notes</summary>

If teams split on question two, point at the word greedy. The learner does not look ahead, it takes the biggest gain right now.

</details>

## Discussion Prompt

> Decision trees are prized in medicine and lending because they can be read and audited. A random forest is more accurate but opaque. If you were the regulator, when would you insist on the tree, and what evidence would let you accept the forest?

**Do:** Write one condition that favors the tree and one piece of evidence that would let you accept the forest.

<details><summary>Speaker notes</summary>

There is no single right answer. Listen for reasoning about cost of error, who is affected, and whether the forest can be audited another way, for example through feature importances and tests on held-out groups.

</details>
