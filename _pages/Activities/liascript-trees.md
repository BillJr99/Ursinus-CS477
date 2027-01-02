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

**Roles:** one driver runs the notebook, one recorder writes each split, one checker recomputes one entropy, and one reporter shares one disagreement. Rotate every section.

**Today's Plan**

1. Entropy and Gini impurity.
2. One split by hand: information gain on the tennis data.
3. Overfitting, pruning, and the random forest.
4. Running a tree against a forest in code.

<details><summary>Speaker notes</summary>

We have built several machine learning models already. Earlier we learned the vocabulary: examples, features, labels, and the split between training and test data. Today we use all of it in a tree. The idea is simple, and the arithmetic is the part to practice, so we will do one split completely by hand.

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

Let students play the game before the discussion, and collect the question counts. Ask the Discuss question after a few rounds, so they can reason from their own games. Then point out that the tree learner plays this game and measures the quality of a question with a formula, which is what the next slides build.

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

Give pairs time with the arithmetic and check the logarithms around the room; most errors are there. Ask them to compare the two nodes before you say anything about the result. For the Discuss question, ask for one extreme case in words before they reach for the formula.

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

Let students compute both cases and then lay the results beside the entropy table. Ask what shape they notice and what stays the same between the two measures. Mention cost only after they have compared the formulas.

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

Ask for a prediction about what happens on new data before showing anything, and listen for the word memorize. For the sketch, have teams compare where they chose to stop and ask for a reason. This is the overfitting row from the previous module with a concrete cause. We will see it with numbers in two slides.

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

Give pairs a minute on the Discuss question, and ask for an example with a number of trees, not a slogan. In the drawing task, circulate and ask where the three trees disagree and why. Feature importances are a first look at the explainability questions we take up in the Explainable AI module.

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

Collect written predictions for the three depths before anyone runs the cell, then compare them with the output. When they read the printed tree aloud as if-then rules, listen for students who skip a branch. Run the cell yourself before class so you know what this seed produces.

</details>

## Trees Meet Their Linear Rivals

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/linear_logistic_regression_demo.ipynb)

This demo builds linear and logistic regression step by step on 2D data. Run it after the regression module, with your tree goggles on:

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

## Exercises

1. Compute the entropy of a 2 yes / 6 no node and compare it with the 6 yes / 2 no node in the table.
   *You've succeeded when:* both entropies are 0.811 bits, and you can say why the result does not depend on which class is the majority.
2. Split the tennis data on Outlook and compute its information gain by hand.
   *You've succeeded when:* you get about 0.247 bits, and you can say why the learner picks Outlook over Humidity.
3. Grow a tree on `make_moons` at `max_depth` 1, 3 and `None` and record train and test accuracy.
   *You've succeeded when:* train accuracy rises to 1.00 while test accuracy turns, and you name the depth where it turns.
4. Compare the depth-`None` tree with a 200-tree random forest on the same split.
   *You've succeeded when:* the forest test accuracy is at least as high and you can say what the forest averaged away.

<details><summary>Speaker notes</summary>

If you only do one, do number 3. It shows the overfitting turn with the printed numbers from the cell.

</details>

## Check Yourself

A node holds 4 positive and 4 negative examples. Its entropy is:

[( )] 0 bits.
[( )] 0.5 bits.
[(X)] 1 bit.
[( )] 2 bits.

In the worked split, Humidity earned $IG = 0.151$ bits while Outlook earns $\approx 0.247$ bits on the same data. The learner should:

[(X)] split on Outlook first, because greedy selection takes the largest information gain.
[( )] split on Humidity first because its children are balanced in size.
[( )] split on both simultaneously.
[( )] always prefer binary features.

Why do random forests randomly restrict the features available at each split?

[( )] To make each tree train faster, nothing more.
[(X)] To decorrelate the trees so their errors cancel when averaged.
[( )] To guarantee each tree is unbiased.
[( )] To prevent any feature from ever dominating predictions.

**Discuss:** Explain your answer to the third question to a teammate in one sentence.

<details><summary>Speaker notes</summary>

If teams split on a question, ask each side to point at the exact word or line in the slide that supports its answer. Do not announce which option is correct.

</details>

## Discussion Prompt

> Decision trees are prized in medicine and lending because they can be read and audited. A random forest is more accurate but opaque. If you were the regulator, when would you insist on the tree, and what evidence would let you accept the forest?

**Do:** Write one condition that favors the tree and one piece of evidence that would let you accept the forest.

<details><summary>Speaker notes</summary>

There is no single right answer. Listen for reasoning about cost of error, who is affected, and whether the forest can be audited another way, for example through feature importances and tests on held-out groups.

</details>

A full worked tutorial, with the same Outlook split and a pruning curve, is at [Decision Trees](https://www.billmongan.com/Ursinus-CS477/Tutorials/DecisionTrees).

## Reflection

**Personal:** A decision you had to defend in words, not with a number. What made it convincing?

**Technical:** When a printed tree is easier to defend than a 200-tree forest, and what evidence would let you accept the forest instead?

**Societal:** A lender or a clinician who uses a tree. Who is harmed when the tree's one deep path encodes an old bias?
