<!--
author:   William M. Mongan
language: en
narrator: US English Male
comment:  Render via https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-datafeatures.md
import:   https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md
link:     https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-5
           https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap
-->


# Thinking in Data and Features: A Machine Learning Overview

Until now our programs followed rules we wrote. Machine learning finds the rules from examples. Before any algorithm, we need a way to describe the world as data, and a way to check honestly whether a model learned anything.

**By the end of today you can:**

- Describe a dataset as a table of examples, features and labels
- Name the three learning paradigms and tell regression from classification
- Explain why we evaluate on data the model never saw
- Spot missing values, scaling problems, leakage and unrepresentative data

<details><summary>Speaker notes</summary>

Every model we meet this semester, from regression to trees to neural networks, uses the same vocabulary. If you learn these words today, the next ten weeks are variations on one theme. We will also meet the two things that go wrong most often: memorizing the training data, and leaking the answer into the features.

</details>

## How Today Runs

| Part | What your team does |
|---|---|
| Feature weights | Read how a credit score weights its features |
| The data matrix | Label the rows and columns of a small table |
| Learning paradigms | Name the paradigm for three problems |
| Generalization | Say what a test score does and does not tell you |
| Data hygiene | Find one leak in a workflow |

**Do:** Move to your team and rotate roles (Manager, Recorder, Presenter, Reflector). The Recorder keeps the team's list of the three biggest leaks.

<details><summary>Speaker notes</summary>

The plan is the shape of the meeting, not a minute-by-minute script. Let a team that is productive stay on a part a little longer.

</details>

## Warm-Up: Feature Weights in a Credit Score

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/CreditScoreFeatureWeightEstimator.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-creditscorefeatureweightestimator-7): [cell 7](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-creditscorefeatureweightestimator-7) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-creditscorefeatureweightestimator-9) <!-- code-viz link -->

**Discuss:** A bank wants to score loan applicants. Which facts about a person would you hand to a program, and which would you keep out?

**Do:** Open the notebook and spend ten minutes reading how it estimates weights from data. Hold on to the idea that learning means estimating weights.

<details><summary>Speaker notes</summary>

Do not worry about the details of the notebook yet. I want you to see that the weights are not typed in by a person. They come out of the data. We will come back to how in week 7.

</details>

## Programs That Write Themselves

Traditional programming:

```text
rules + data  →  [ program ]  →  answers
```

Machine learning flips the arrows:

```text
data + answers  →  [ learning ]  →  rules (a "model")
```

Nobody can hand-write rules that recognize a cat in pixels. Given 100,000 labeled photos, an algorithm can find those rules as parameters. The rules are only as good, and only as fair, as the examples they came from.

**Discuss:** Name a task where you could write the rules yourself, and one where you could not.

**Do:** Write one example of each on the board.

<details><summary>Speaker notes</summary>

Collect examples on the board from several teams before offering your own. Push on any task students call impossible: ask what they would need to write down. Keep the two lists side by side so the contrast is visible.

</details>

## The Data Matrix: Examples by Features

Most datasets this semester are a table $X \in \mathbb{R}^{n \times d}$: $n$ **examples** (rows) and $d$ **features** (columns). Supervised learning adds a **label** vector $y$.

| # | sq. ft. ($x_1$) | bedrooms ($x_2$) | age in yrs ($x_3$) | price $y$ |
|---|---|---|---|---|
| 1 | 1400 | 3 | 20 | \$245,000 |
| 2 | 2100 | 4 | 5  | \$389,000 |
| 3 | 950  | 2 | 45 | \$155,000 |

A **feature** is a measurable property we choose to show the learner. Each example is then a point in $d$-dimensional space. Distances give us k-NN and clustering, separating planes give us perceptrons and SVMs, and projections give us PCA.

**Discuss:** "Age of house" and "year built" carry the same information. "Distance to the nearest school" and "ZIP code" do not. What could a ZIP code quietly stand in for?

**Do:** Pick the label and three features for predicting whether a student passes a course.

<details><summary>Speaker notes</summary>

Choosing features is modeling. It is where your knowledge of the problem comes in, and also your judgment about fairness. For the Discuss question, let several students answer before you add anything, and ask what could go wrong if the stand-in were used. In the Do, have each team defend its three features to another team.

</details>

## Three Learning Paradigms

| Paradigm | Given | Learns | Course examples |
|---|---|---|---|
| **Supervised** | features + labels $(x_i, y_i)$ | map $x \to y$ | regression, trees, SVMs, neural nets |
| **Unsupervised** | features only $(x_i)$ | structure in $X$ | k-means, density estimation, PCA |
| **Reinforcement** | states, actions, rewards | a decision **policy** | value iteration, Q-learning |

Inside supervised learning, predicting a **number** is *regression* and predicting a **category** is *classification*.

**Discuss:** Is predicting tomorrow's electricity demand regression or classification? What if we predict only "high" or "low"?

**Do:** Sort these into the table: grouping customers by buying habits, a robot learning to walk, predicting a house price.

<details><summary>Speaker notes</summary>

Let teams sort the three examples before you confirm any placement, and ask each team for its reason. Where teams disagree, ask what the data would have to include for each reading to hold. For the Discuss question, ask what the output looks like in each version.

</details>

## Two Ways to Use Features

1. **Weighted sums (linear models).** Score $= w_1 x_1 + w_2 x_2 + \dots + b$. Learning means choosing the weights. This starts in weeks 7 to 9, and stacked weighted sums become neural networks.
2. **Question trees (decision trees).** "Is sq. ft. > 1500? If so, is age < 10?" Learning means choosing which questions to ask and in what order. We come back to this at week 10.

A toy credit score with a weighted sum:

1. Features: income (\$k) $x_1 = 60$, late payments last year $x_2 = 2$.
2. Weights: $w_1 = 1.5$ (income helps), $w_2 = -20$ (lateness hurts), bias $b = 10$.
3. Score $= 1.5(60) - 20(2) + 10 = 90 - 40 + 10 = 60$. This is one dot product.
4. Approve if the score is above 50, so we approve. A threshold turns a number into a decision.

**Discuss:** What happens to the score if the applicant has one more late payment?

**Do:** Change the weights so lateness hurts less, and recompute the decision.

<details><summary>Speaker notes</summary>

The score is the same dot product from our intro module. The threshold is what makes it a classifier. That is the whole idea of a linear model, and the rest of the semester is about learning good weights.

</details>

## Generalization: The Only Score That Counts

A model that memorizes its training data can score 100% and still be useless. What matters is performance on **unseen** data. We call that **generalization**.

1. **Split** the data first, for example 80% train and 20% test.
2. **Fit** the model on the training set only.
3. **Evaluate** once on the untouched test set. That number is your honest estimate.
4. Never tune on the test set. If you need to tune, hold out a **validation set** (or cross-validate, in the Model Evaluation module).

| | **Underfitting** | **Overfitting** |
|---|---|---|
| Model is | too simple | too flexible |
| Training error | high | very low |
| Test error | high | high |
| Fix | richer features or model | more data, regularization, pruning |

**Discuss:** Why is training accuracy a poor guide to how a model will do next month?

**Do:** For each column of the table, say which of training and test error you would check first.

<details><summary>Speaker notes</summary>

Give pairs a minute with the Discuss question and ask for a concrete scenario, not a definition. For the Do, ask which number each column of the table would make you doubt first. We will name these two failure modes all semester, so make sure the table is understood before moving on.

</details>

## Data Hygiene

Most real ML effort is data work. Check these five things:

1. **Missing values.** Drop them, fill them with the mean or median, or add a "was missing" flag. Each choice changes the model.
2. **Scaling.** Features on wildly different scales distort distance-based and gradient-based methods. Standardize with $x' = (x - \mu)/\sigma$.
3. **Categorical encoding.** One-hot encode "red/green/blue" as three 0/1 columns, so you do not invent a false order.
4. **Leakage.** No feature may hold information you would not have at prediction time. Leakage gives spectacular test scores and failed deployments.
5. **Representativeness.** A model trained on one hospital, one country or one decade inherits those limits silently.

**Discuss:** A feature called "loan was repaid" is in a model that predicts loan repayment. What happens in training, and what happens in deployment?

**Do:** Pick two items from the list and say how you would check for each in a real dataset.

<details><summary>Speaker notes</summary>

The Machine Learning Systems readings for this session go deeper on pipelines, labeling and monitoring. The one to remember is leakage. If a score looks too good, suspect leakage first.

</details>

## Runnable Code: The Whole Workflow

<!-- run: id=cs477-liascript-datafeatures-1 viz=env -->
```python
import numpy as np
rng = np.random.default_rng(477)

# 1. "Collect" data: y = 3*x1 + 20*x2 + noise  (n=200, d=2)
n = 200
X = np.column_stack([rng.uniform(0, 10, n), rng.integers(1, 5, n)])
y = 3 * X[:, 0] + 20 * X[:, 1] + rng.normal(0, 4, n)

# 2. Split BEFORE fitting (80/20)
idx = rng.permutation(n)
train, test = idx[:160], idx[160:]

# 3. Fit a weighted-sum model on TRAINING data only (least squares)
Xb = np.column_stack([X, np.ones(n)])                  # add bias column
w, *_ = np.linalg.lstsq(Xb[train], y[train], rcond=None)
print("learned weights:", np.round(w, 2), " (true: [3, 20, 0])")

# 4. Evaluate on the untouched TEST split
pred = Xb[test] @ w
rmse = np.sqrt(np.mean((pred - y[test]) ** 2))
print("test RMSE:", round(rmse, 2), " (noise floor was 4)")
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-datafeatures-1) <!-- code-viz link -->

**Discuss:** Before you run it, what weights and test error do you expect?

**Do:** Run it, then change the noise from 4 to 20 and rerun. What happens to the weights and the test RMSE?

<details><summary>Speaker notes</summary>

Collect predictions on the board before anyone runs the cell, then compare them with the output. When students change the noise, ask them to say what they expect before rerunning. Why `lstsq` finds those weights is the opening question of week 7, and the answer is calculus plus linear algebra.

</details>

## Check Yourself

A colleague reports 99.8% accuracy, measured on the same data used to fit the model. What can you conclude?

[( )] The model will generalize roughly that well.
[(X)] Very little. Training-set performance cannot distinguish learning from memorization.
[( )] The model has underfit.
[( )] The features must have been well chosen.

Predicting tomorrow's electricity demand (a number) from weather features, using historical labeled records, is:

[( )] unsupervised classification.
[( )] reinforcement learning.
[(X)] supervised regression.
[( )] supervised classification.

Which scenario describes data leakage?

[( )] Standardizing features to zero mean.
[(X)] Including "number of fraud investigations opened on this transaction" as a feature for predicting fraud.
[( )] Using 5-fold cross-validation.
[( )] One-hot encoding a color feature.

**Discuss:** Compare your answers with your team and settle any disagreement.

<details><summary>Speaker notes</summary>

If a team splits on a question, have each side state its reasoning aloud and ask the other side to find the weak step. Do not announce which option is correct; ask which part of the problem statement would settle it.

</details>

## Discussion Prompt

> Suppose you are building an admissions-support model for a college. Propose five candidate features. For each, state what it measures, what it might *proxy* for, and whether you would keep it. Where does feature engineering become a values decision?

**Do:** Write your five features and your keep-or-drop decisions on the board.

**You've succeeded when** another team can say what each feature measures and why you kept or dropped it.

<details><summary>Speaker notes</summary>

There is no single right list. I want to hear the reasoning, especially where a feature that seems neutral stands in for something you would not use directly.

</details>

## Reflection

Take five minutes and write one sentence for each of these.

- **Personal.** What idea from today changed how you think about a feature you would question now?
- **Technical.** What is one question you still have about splitting and leakage?
- **Societal.** Who benefits and who is affected by a decision made from features?

**Do:** Post your three sentences in the team chat before you leave.

<details><summary>Speaker notes</summary>

Collect the personal line informally. The point is that the technical work connects to a system they already use and to a decision that lands on someone else.

</details>
