# Bayesian Inference and Probabilistic Reasoning
<!--
author:   William M. Mongan
language: en
narrator: US English Male

comment: Render with https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-bayesianinference.md

import: https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md

link:   https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-4
        https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap
-->


# Bayesian Inference and Probabilistic Reasoning

Bayes' rule is one line of algebra, and it is how an agent changes its mind. We start with a diagnostic test, then use the same update for coin bias, a pursuit game, text classification and robot localization.

**By the end of today you can:**

- Compute a posterior from a prior and a likelihood, and explain the base-rate effect
- Update a Beta prior on coin flips, and read the posterior mean
- Run the predict and update steps of a Bayes filter on a grid
- Train a small Naive Bayes classifier with smoothing
- Say what a Kalman filter adds to the Bayes filter, and what the gain controls

<details><summary>Speaker notes</summary>

Last time we built the probability toolkit. Today we use it. The whole class is one idea, prior times likelihood, normalized, and we will apply it five times so that it stops feeling like a formula and starts feeling like a habit. Keep the notebooks open in a tab. We will run code on most slides.

</details>

## Notebooks for This Module

Each notebook has a visualizer. Open the one that matches the slide we are on.

**Diagnostic testing and belief updating**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/Bayesian_Diagnostic_Test_Belief_Updating.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-bayesian-diagnostic-test-belief-updating-1): [cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-bayesian-diagnostic-test-belief-updating-1) [cell 3](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-bayesian-diagnostic-test-belief-updating-3) [cell 4](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-bayesian-diagnostic-test-belief-updating-4) [cell 6](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-bayesian-diagnostic-test-belief-updating-6) [cell 7](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-bayesian-diagnostic-test-belief-updating-7) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-bayesian-diagnostic-test-belief-updating-8) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-bayesian-diagnostic-test-belief-updating-9) <!-- code-viz link -->

**Robot localization heatmaps**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/Bayesian_Robot_Localization_Heatmaps_From_Scratch.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-bayesian-robot-localization-heatmaps-from-scratch-1): [cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-bayesian-robot-localization-heatmaps-from-scratch-1) [cell 3](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-bayesian-robot-localization-heatmaps-from-scratch-3) [cell 7](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-bayesian-robot-localization-heatmaps-from-scratch-7) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-bayesian-robot-localization-heatmaps-from-scratch-8) [cell 10](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-bayesian-robot-localization-heatmaps-from-scratch-10) [cell 11](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-bayesian-robot-localization-heatmaps-from-scratch-11) [cell 12](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-bayesian-robot-localization-heatmaps-from-scratch-12) <!-- code-viz link -->

**Kalman filtering in a maze**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/Kalman_Filter_Robot_Localization_Maze_Heatmaps.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-kalman-filter-robot-localization-maze-heatmaps-1): [cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-kalman-filter-robot-localization-maze-heatmaps-1) [cell 3](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-kalman-filter-robot-localization-maze-heatmaps-3) [cell 6](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-kalman-filter-robot-localization-maze-heatmaps-6) [cell 7](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-kalman-filter-robot-localization-maze-heatmaps-7) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-kalman-filter-robot-localization-maze-heatmaps-8) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-kalman-filter-robot-localization-maze-heatmaps-9) [cell 10](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-kalman-filter-robot-localization-maze-heatmaps-10) <!-- code-viz link -->

**Naive Bayes, step by step**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/naive_bayes_step_by_step.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-naive-bayes-step-by-step-3): [cell 3](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-naive-bayes-step-by-step-3) [cell 4](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-naive-bayes-step-by-step-4) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-naive-bayes-step-by-step-8) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-naive-bayes-step-by-step-9) <!-- code-viz link -->

**Discuss:** Which of these four ideas (testing, localization, Kalman filtering, classification) do you think shares the most with the others?

**Do:** Open the diagnostic notebook now and leave it open.

<details><summary>Speaker notes</summary>

I will point back to these as we go. The visualizer links let you step through the cells without running anything yourself, which helps when a cell is slow on a laptop.

</details>

## Notation and Setup

- Random variables are uppercase ($X, Y$), and their values are lowercase ($x, y$).
- Probabilities are $p(x)$, and conditionals are $p(x \mid y)$.
- Data is $\mathcal{D}$, parameters are $\theta$.

<!-- run: id=cs477-liascript-bayesianinference-1 viz=env -->
```python
import math
import numpy as np
from typing import Dict, Callable

np.set_printoptions(precision=4, suppress=True)
print("NumPy ready for small demonstrations.")
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-bayesianinference-1) <!-- code-viz link -->

**Discuss:** Why do we write the posterior as $p(\theta \mid \mathcal{D})$ and not $p(\mathcal{D} \mid \theta)$? Say what each one answers.

**Do:** Run the cell, then write the two quantities on your whiteboard with a one-line meaning each.

<details><summary>Speaker notes</summary>

Mixing up these two conditionals is the most common error in this unit, so listen for it in the Discuss answers. Have students say each quantity as a question in plain English. If they get stuck, ask which one an agent needs to act on.

</details>

## Bayes' Rule and the Diagnostic Test

For events $A, B$ with $p(B) > 0$:

$$
p(A \mid B) = \frac{p(B \mid A)\, p(A)}{p(B)}, \qquad p(B) = \sum_i p(B \mid A_i)\, p(A_i).
$$

For parameters and data, $p(\theta \mid \mathcal{D}) \propto p(\mathcal{D} \mid \theta)\, p(\theta)$, with the evidence $p(\mathcal{D}) = \int p(\mathcal{D} \mid \theta)\, p(\theta)\, d\theta$ as the normalizer.

A test has **sensitivity** $\text{Se}=p(T{=}+ \mid H{=}1)$ and **specificity** $\text{Sp}=p(T{=}- \mid H{=}0)$. With prior $\pi = p(H{=}1)$, a positive result gives

$$
p(H{=}1 \mid T{=}+) = \frac{\text{Se}\, \pi}{\text{Se}\,\pi + (1-\text{Sp})(1-\pi)}.
$$

Start with one number:

<!-- run: id=cs477-liascript-bayesianinference-8 viz=env -->
```python
pi = 0.01  # prior disease probability
Se, Sp = 0.95, 0.95
post = (Se*pi) / (Se*pi + (1-Sp)*(1-pi))
print(f"Posterior probability given positive test: {post:.3f}")
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-bayesianinference-8) <!-- code-viz link -->

Now vary the prior. PPV is the posterior after a positive test, and NPV is the posterior that the condition is absent after a negative one.

<!-- run: id=cs477-liascript-bayesianinference-2 viz=env -->
```python
def ppv(pi: float, Se: float, Sp: float) -> float:
    return (Se*pi) / (Se*pi + (1-Sp)*(1-pi))

def npv(pi: float, Se: float, Sp: float) -> float:
    return (Sp*(1-pi)) / (Sp*(1-pi) + (1-Se)*pi)

priors = [0.01, 0.1, 0.5]
Se, Sp = 0.95, 0.95
for p0 in priors:
    print(f"Prior={p0:.2f}  PPV={ppv(p0,Se,Sp):.3f}  NPV={npv(p0,Se,Sp):.3f}")
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-bayesianinference-2) <!-- code-viz link -->

**Discuss:** Se and Sp stay at 0.95 in every row. Why does PPV still change so much?

**Do:** Change the priors to `[0.005, 0.05, 0.5]` and rerun. Write down what happens to PPV and NPV.

<details><summary>Speaker notes</summary>

Have teams predict what will happen to PPV before they rerun. Wait for them to explain it in their own words before you add anything. If they get stuck, ask them to imagine 1,000 people and count who is in each group, as we did last time. Listen for the phrase "base rate".

</details>

## Beta-Binomial: Updating a Coin

Say a coin comes up heads with unknown probability $\theta$. Use a $\text{Beta}(\alpha, \beta)$ prior. After $k$ heads in $n$ flips, the posterior is still a Beta, which is why we call the prior **conjugate**:

$$
p(\theta \mid k,n) = \text{Beta}(\alpha + k, \beta + n - k), \qquad \mathbb{E}[\theta \mid k,n] = \frac{\alpha + k}{\alpha + \beta + n}.
$$

The MAP estimate is $\frac{\alpha + k - 1}{\alpha + \beta + n - 2}$ when $\alpha, \beta > 1$.

<!-- run: id=cs477-liascript-bayesianinference-3 viz=env -->
```python
import scipy.stats as st

def beta_posterior(alpha, beta, k, n):
    return alpha + k, beta + (n - k)

def posterior_predictive(alpha, beta, m=1):
    # Predictive for m future Bernoulli trials: mean of Bernoulli is E[theta]
    return (alpha) / (alpha + beta)

alpha, beta = 2, 2
k, n = 12, 20
a_post, b_post = beta_posterior(alpha, beta, k, n)
print("Posterior Beta(alpha, beta):", a_post, b_post)
print("Posterior mean:", a_post/(a_post+b_post))
print("Posterior predictive mean for next trial:", posterior_predictive(a_post, b_post))
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-bayesianinference-3) <!-- code-viz link -->

**Discuss:** Predict the posterior mean before you run it. Is it above or below $12/20$, and why?

**Do:** Change the prior to `alpha, beta = 20, 20` and rerun. How much does 20 flips move you now?

<details><summary>Speaker notes</summary>

Ask students to write their prediction on paper before they run the cell, so they can check it. After the Do, compare how far the posterior moved with the two priors, and connect it to regularization in regression. Ask what a prior of 20 and 20 says about how much they already believe.

</details>

## Gaussian Mean With Known Variance

Say $\sigma^2$ is known and $\mu \sim \mathcal{N}(\mu_0, \tau_0^2)$. Then the posterior is Gaussian:

$$
\mu \mid \mathcal{D} \sim \mathcal{N}\!\left(\frac{\mu_0/\tau_0^2 + n\bar{x}/\sigma^2}{1/\tau_0^2 + n/\sigma^2}, \; \frac{1}{1/\tau_0^2 + n/\sigma^2}\right).
$$

The mean is a **precision-weighted average** of $\mu_0$ and $\bar{x}$, where precision is one over variance. If the variance is also unknown, the conjugate prior is Normal-Inverse-Gamma.

**Discuss:** Who gets more weight, the prior or the data, as $n$ grows?

**Do:** Use $\mu_0 = 0$, $\tau_0^2 = 1$, $\sigma^2 = 4$, $n = 4$ and $\bar{x} = 2$. Compute the posterior mean by hand.

<details><summary>Speaker notes</summary>

Let teams do the hand calculation and compare answers. Ask them to say in words which source gets more weight and why. Then ask what changes as n grows. We will see the same weighting again in the Kalman gain, so tell them to remember it.

</details>

## The Chase Game: A Bayes Filter You Can Play

[`bayesian_chase.py`](https://github.com/BillJr99/Ursinus-CS477/blob/gh-pages/files/bayesian_chase.py) is a terminal stealth game. You move with WASD, and the enemy's whole "mind" is a Bayes filter. Download it and run `python3 bayesian_chase.py` locally, since it uses `curses` and will not run in Colab.

On a $10 \times 10$ grid the enemy keeps a **belief** for every cell:

$$
\texttt{belief[r][c]} = P(\text{player at } (r,c)), \qquad \sum_{r,c} \texttt{belief[r][c]} = 1.
$$

Each tick runs one full cycle: prior, then prediction through the motion model, then posterior through the sound likelihood. The screen draws the belief as a heatmap, so you can watch a posterior change as you play.

**Discuss:** The enemy starts with no information. What should the belief look like?

**Do:** Play for two minutes. Describe in one sentence what the heatmap does when you stand still and when you move.

<details><summary>Speaker notes</summary>

Let them play first. The game is the point of this unit. After this slide we take the game apart one step at a time, and every step is one of the formulas they already used on the coin and the test.

</details>

## Steps 1 and 2: Prior and Prediction

At the start every one of the 100 cells gets $1/100 = 0.01$, a **uniform prior**. It is nonnegative and sums to 1, so it obeys the axioms.

You might move, so the belief must blur. From any cell you stay or step N, S, E or W, each equally likely, and walls remove options:

```pseudocode
def motion_update(belief):
    new_belief = zeros(HEIGHT, WIDTH)
    for r, c in all_cells:
        moves = [(r, c)] + in_bounds_neighbors(r, c)   # stay + N/S/E/W
        p_move = belief[r][c] / len(moves)             # split the mass equally
        for nr, nc in moves:
            new_belief[nr][nc] += p_move               # total probability!
    return new_belief
```

This is total probability as code: $P(x_t) = \sum_{x'} P(x_t \mid x')\, P(x')$.

On a $1 \times 3$ corridor with belief $[1, 0, 0]$, cell 0 has two destinations, so each gets $1/2$. The belief becomes $[0.5, 0.5, 0]$, and one more step gives $[0.375, 0.4375, 0.1875]$. Prediction alone only spreads belief out.

**Discuss:** Without any observation, where does the belief end up after many ticks?

**Do:** Work out the third step of the corridor by hand.

<details><summary>Speaker notes</summary>

Ask for a sketch of the belief after many ticks before anyone runs anything. For the Do, check that students apply the motion model to every cell and not only the most likely one. Ask what an observation would do to this picture. That is the next slide.

</details>

## Steps 3 and 4: Likelihood and Posterior

When you move within `HEARING_RADIUS = 5`, the enemy hears a noisy direction $d_{\text{obs}} \in \{N, S, E, W\}$. With `P_CORRECT_DIR = 0.75`:

$$
P(d_{\text{obs}} \mid \text{player at } x) =
\begin{cases}
0.75 & \text{if the true direction to } x \text{ equals } d_{\text{obs}} \\
\frac{1 - 0.75}{3} \approx 0.0833 & \text{otherwise}
\end{cases}
$$

The observation is fixed ("I heard East") and the hypotheses vary (which cell?). So a likelihood is a function of the hypothesis, not a distribution over observations.

```pseudocode
def sound_update(belief, enemy_pos, observed_dir):
    for r, c in all_cells:
        likelihood        = 0.75 if direction_to((r,c)) == observed_dir else 0.25/3
        new_belief[r][c]  = belief[r][c] * likelihood     # posterior ∝ likelihood × prior
    return normalize(new_belief)                          # divide by the evidence
```

On a $2 \times 2$ grid the enemy sits at $(0,0)$ and hears East. The prior is $0.25$ per cell.

| Cell | Likelihood | Times prior |
|---|---|---|
| $(0,0)$ | 0 (same cell, no direction) | 0 |
| $(0,1)$ | 0.75 (due East) | 0.1875 |
| $(1,0)$ | 0.0833 (South) | 0.0208 |
| $(1,1)$ | 0.0833 (bucketed South) | 0.0208 |

The evidence is $0.2292$, so the posterior is $0,\ 0.818,\ 0.091,\ 0.091$. One noisy sound took the eastern cell from 25% to 82%.

**Discuss:** Why does the enemy keep 18% on the other cells?

**Do:** Redo the table if the enemy hears South instead.

<details><summary>Speaker notes</summary>

This is the same arithmetic as the diagnostic test: multiply prior by likelihood, then divide by the total. If vision is available, the likelihood is 1 on your true cell and 0 everywhere else, so the belief collapses to one cell. If an unlikely sound drives the total to zero, the code resets to uniform, which is an honest admission that the model was wrong.

</details>

## Step 5: Acting on the Posterior

The enemy chases the **MAP estimate**, the peak of the belief (`find_belief_peak`), stepping to reduce Manhattan distance, with a little randomness from `RANDOM_MOVE_PROB`. We infer first, then act.

Edit the parameters, and predict before you run:

1. `P_CORRECT_DIR = 0.25`: pure noise, since one in four directions is right by chance.
2. `P_CORRECT_DIR = 1.0`: perfect sound.
3. A wider `HEARING_RADIUS`.

**Discuss:** For each change, will the enemy get better or worse at finding you, and why?

**Do:** Test your three predictions in the game and note which one surprised you.

<details><summary>Speaker notes</summary>

Have teams write down all three predictions before they touch the game, and then compare. Ask each team which prediction surprised them. Listen for explanations that mention both the prediction step and the update step, and push on any that mention only one.

</details>

## Loss, Risk and Bayes Estimators

Given a loss $L(\theta, a)$ and a posterior $p(\theta \mid \mathcal{D})$, the **Bayes action** minimizes the posterior risk:

$$
a^* \in \arg\min_a \int L(\theta, a)\, p(\theta \mid \mathcal{D})\, d\theta.
$$

| Loss | Bayes estimator |
|---|---|
| Squared error $(\theta-a)^2$ | Posterior mean |
| Absolute error | Posterior median |
| 0-1 loss | MAP |

**Discuss:** The enemy in the game uses the MAP. When would the posterior mean be a bad place to walk to?

**Do:** Sketch a belief with two separate peaks and mark the mean, median and MAP.

<details><summary>Speaker notes</summary>

Ask for a sketch before any discussion. Have a team draw their two-peaked belief on the board and mark all three estimators. Then ask what cost of being wrong each one matches. The goal is for them to see that the estimator should match the cost, not the habit.

</details>

## Naive Bayes

For a class $Y$ and features $X_1,\dots,X_d$, assume the features are independent given the class:

$$
\hat{y} = \arg\max_y \; p(y) \prod_{j=1}^d p(x_j \mid y).
$$

- **Bernoulli:** binary features.
- **Multinomial:** word counts, with $p(\boldsymbol{x} \mid y) \propto \prod_j \phi_{jy}^{\,x_j}$.
- **Gaussian:** real features, with $X_j \mid Y=y \sim \mathcal{N}(\mu_{jy}, \sigma_{jy}^2)$.

**Smoothing.** A Dirichlet prior on $\boldsymbol{\phi}_y$ gives add-$\alpha$ estimates (Laplace smoothing at $\alpha = 1$):

$$
\hat{\phi}_{jy} = \frac{N_{jy} + \alpha_j}{\sum_{k=1}^d (N_{ky} + \alpha_k)}.
$$

**Log space.** To avoid underflow, add logs: $\log p(y \mid \boldsymbol{x}) \propto \log p(y) + \sum_j x_j \log \phi_{jy}$.

**Calibration.** Naive Bayes scores can be overconfident. For costs $C_{\text{FN}}, C_{\text{FP}}$, predict class 1 when $p(Y{=}1 \mid \boldsymbol{x}) \ge C_{\text{FP}} / (C_{\text{FP}} + C_{\text{FN}})$.

**Discuss:** What goes wrong if a word never appears in the training data for one class and we do not smooth?

**Do:** Open the Naive Bayes notebook and find the cell that computes $\hat{\phi}$.

<details><summary>Speaker notes</summary>

Give teams a minute with the Discuss and ask them to describe what happens to the product. Then ask what we could do about it, and what that choice says about our beliefs before seeing data. Connect it to the prior from earlier today. For the Do, ask them to say what the cell is computing.

</details>

## Naive Bayes in Code

<!-- run: id=cs477-liascript-bayesianinference-4 viz=env -->
```python
from collections import Counter
import math

docs = [
    ("sports win team game", 1),
    ("team scores goal win", 1),
    ("election debate policy", 0),
    ("policy vote election", 0),
]
# Build vocabulary and counts
vocab = sorted({w for s,_ in docs for w in s.split()})
V = len(vocab)
cls_counts = Counter(y for _,y in docs)
word_counts = {0: Counter(), 1: Counter()}
for s,y in docs:
    for w in s.split():
        word_counts[y][w] += 1

alpha = 1.0  # Laplace smoothing
phi = {y: {} for y in cls_counts}
for y in cls_counts:
    total = sum(word_counts[y].values()) + alpha*V
    for w in vocab:
        phi[y][w] = (word_counts[y][w] + alpha) / total

def log_score(text):
    toks = text.split()
    scores = {}
    for y in cls_counts:
        logp = math.log(cls_counts[y]/sum(cls_counts.values()))
        for w in toks:
            logp += math.log(phi[y].get(w, 1.0/(sum(word_counts[y].values())+alpha*V)))
        scores[y] = logp
    return max(scores, key=scores.get), scores

print(log_score("team win goal"))
print(log_score("policy debate"))
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-bayesianinference-4) <!-- code-viz link -->

The same classifier with scikit-learn:

<!-- run: id=cs477-liascript-bayesianinference-9 viz=env -->
```python
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer

docs = ["team wins match", "player scores goal", "debate election policy"]
y = [1, 1, 0]
vec = CountVectorizer()
X = vec.fit_transform(docs)
nb = MultinomialNB()
nb.fit(X, y)
print(nb.predict(vec.transform(["goal win team"])))
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-bayesianinference-9) <!-- code-viz link -->

**Discuss:** Why does the hand-written version print scores while scikit-learn prints only a label?

**Do:** Add one more document to each class and see whether the prediction for `"team win goal"` changes.

<details><summary>Speaker notes</summary>

Let students compare the two programs for a minute and say how each works. Ask what each one hides and what each one shows. Check that after adding documents, they say why the prediction did or did not change.

</details>

## Naive Bayes vs. Logistic Regression

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/linear_logistic_regression_demo.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-logistic-regression-demo-1): [cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-logistic-regression-demo-1) [cell 2](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-logistic-regression-demo-2) [cell 5](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-logistic-regression-demo-5) [cell 6](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-logistic-regression-demo-6) [cell 7](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-logistic-regression-demo-7) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-logistic-regression-demo-8) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-logistic-regression-demo-9) [cell 13](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-logistic-regression-demo-13) [cell 14](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-logistic-regression-demo-14) [cell 15](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-logistic-regression-demo-15) [cell 17](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linear-logistic-regression-demo-17) <!-- code-viz link -->

The two models answer one question from opposite directions.

- **Naive Bayes is generative.** It models how a class produces features, $p(\mathbf{x} \mid y)\,p(y)$, and inverts with Bayes' rule.
- **Logistic regression is discriminative.** It models $p(y \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b)$ directly.

In the notebook, look for these:

- Gaussian Naive Bayes with shared variances gives exactly a sigmoid posterior, so both can draw the same boundary.
- With few training points the generative model's assumptions act like a prior and help. With plenty, the discriminative model wins. Shrink the training set and look for the crossover.
- Naive Bayes tends to push probabilities toward 0 or 1, so compare probabilities and not only labels.

**Discuss:** If two features are almost copies of each other, what does Naive Bayes do with the evidence?

**Do:** Run the classification cells at two training-set sizes and write down which model wins at each.

<details><summary>Speaker notes</summary>

Ask for an answer to the Discuss before the Do. Prompt them to think about what happens when the same evidence arrives twice. After the experiment, ask which model wins with little data and which with more, and whether the results match what they predicted.

</details>

## Bayesian Networks

A **Bayesian network** is a directed acyclic graph with a variable at each node. The joint distribution factorizes as

$$
p(x_1,\dots,x_n) = \prod_{i=1}^n p(x_i \mid \text{Pa}(X_i)).
$$

Read conditional independence from the graph with **d-separation**. Exact inference uses variable elimination, and approximate inference uses sampling such as Gibbs.

**Discuss:** Naive Bayes is a network with one parent and many children. Draw it.

**Do:** Write the factorization for your drawing.

<details><summary>Speaker notes</summary>

This is a short taste. The point is that Naive Bayes is a special graph, and that bigger graphs let us keep some dependencies and still compute.

</details>

## The Bayes Filter

Let $X_t$ be a hidden state and $Z_t$ an observation. The belief $b_t(x) = p(x \mid z_{1:t})$ updates in two steps.

**Predict:**
$$
\tilde{b}_t(x) = \sum_{x'} p(x \mid x')\, b_{t-1}(x').
$$

**Update:**
$$
b_t(x) = \frac{p(z_t \mid x)\, \tilde{b}_t(x)}{\sum_{x''} p(z_t \mid x'')\, \tilde{b}_t(x'')}.
$$

This is what the chase enemy does, and what the robot localization notebook draws as heatmaps. Here it is on a ring of 10 cells:

<!-- run: id=cs477-liascript-bayesianinference-5 viz=env setup=cs477-liascript-bayesianinference-1 -->
```python
# 1D ring grid with wrap-around motion and noisy sensor
N = 10
belief = np.ones(N) / N

# Transition: move +1 with prob 0.8, stay with 0.2
def predict(b):
    p = np.zeros_like(b)
    for i in range(N):
        p[(i+1) % N] += 0.8 * b[i]
        p[i] += 0.2 * b[i]
    return p

# Observation: sensor reports landmark at positions {3,7}; correct with 0.7
landmarks = {3,7}
def likelihood(z, i):
    has = (i in landmarks)
    return 0.7 if (z and has) or ((not z) and (not has)) else 0.3

def update(prior, z):
    unnorm = np.array([likelihood(z, i)*prior[i] for i in range(N)])
    return unnorm / unnorm.sum()

# Perform one predict-update step
belief = predict(belief)
belief = update(belief, z=True)
print("Belief sums to:", belief.sum())
print("Argmax state:", np.argmax(belief))
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-bayesianinference-5) <!-- code-viz link -->

A shorter version of one step, with the sensor reading a landmark at cell 3:

<!-- run: id=cs477-liascript-bayesianinference-10 viz=env -->
```python
import numpy as np
belief = np.ones(10) / 10
motion = np.roll(belief, 1) * 0.8 + belief * 0.2  # prediction
sensor = np.array([0.9 if i==3 else 0.1 for i in range(10)])
belief = sensor * motion
belief /= belief.sum()
print("Most probable location:", np.argmax(belief))
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-bayesianinference-10) <!-- code-viz link -->

**Discuss:** If the motion model gets noisier, what happens to the belief?

**Do:** Run several predict-update steps in a row and watch where the belief goes.

<details><summary>Speaker notes</summary>

Ask students to sketch the belief before and after a noisier motion model. For the Do, ask them to describe which step widens the belief and which narrows it. Then ask why we cannot stop correcting after the first good reading.

</details>

## Kalman Filtering

When dynamics and observations are linear and the noise is Gaussian, the Bayes filter has a closed form:

$$
x_t = A x_{t-1} + B u_t + w_t, \quad w_t \sim \mathcal{N}(0, Q), \qquad z_t = H x_t + v_t, \quad v_t \sim \mathcal{N}(0, R).
$$

**Predict:** $\hat{x}_{t\mid t-1} = A \hat{x}_{t-1\mid t-1} + B u_t$, and $P_{t\mid t-1} = A P_{t-1\mid t-1} A^\top + Q$.

**Update:**
$$
K_t = P_{t\mid t-1} H^\top (H P_{t\mid t-1} H^\top + R)^{-1},
$$
$$
\hat{x}_{t\mid t} = \hat{x}_{t\mid t-1} + K_t \big(z_t - H \hat{x}_{t\mid t-1}\big), \qquad P_{t\mid t} = (I - K_t H) P_{t\mid t-1}.
$$

The update comes from multiplying a Gaussian prior by a Gaussian likelihood.

<!-- run: id=cs477-liascript-bayesianinference-6 viz=env -->
```python
import numpy as np

A, H = 1.0, 1.0
Q, R = 0.01, 0.25
xhat, P = 0.0, 1.0  # prior mean and variance
u = 0.0             # no control

zs = [1.2, 0.9, 1.1, 1.0, 0.95]
for z in zs:
    # Predict
    xhat = A*xhat + 0*u
    P = A*P*A + Q
    # Update
    S = H*P*H + R
    K = P*H / S
    xhat = xhat + K*(z - H*xhat)
    P = (1 - K*H)*P
    print(f"z={z:.2f}  xhat={xhat:.3f}  P={P:.3f}")
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-bayesianinference-6) <!-- code-viz link -->

[[MC]]
Increasing the **measurement noise** $R$ will generally make the Kalman gain $K_t$:
- ( ) Larger, trusting the measurement more.
- (x) Smaller, trusting the prediction more.
- ( ) Unchanged.

**Discuss:** Compare the $K$ formula to the precision-weighted average on the Gaussian slide.

**Do:** Change `R` to `4.0` and `0.01` in the code and compare how fast `xhat` follows the measurements.

<details><summary>Speaker notes</summary>

Give teams a minute to put the two formulas side by side. Ask them to say what each term plays the role of. For the Do, ask them to predict which setting follows the measurements faster before they run it. Then ask what K does in each case.

</details>

## Kalman and Bayes Filters

- The Kalman filter is the Bayes filter when beliefs stay Gaussian under linear dynamics and observations.
- An HMM with Gaussian emissions and linear-Gaussian transitions is a **linear dynamical system**, and filtering it is the Kalman recursion.
- The **Extended Kalman Filter** linearizes nonlinear $f$ and $g$ about the current estimate. The **Unscented Kalman Filter** pushes a set of sigma points through the nonlinearity.

The maze notebook designs $A, H, Q, R$ for a grid, draws $\hat{x}_{t\mid t}$ and $P_{t\mid t}$ as heatmaps next to a discrete Bayes filter, and compares sensor noise ($R$) with process noise ($Q$).

To tune, start $R$ from the sensor specification and $Q$ from motion variance. The innovation $z_t - H\hat{x}_{t\mid t-1}$ should be zero-mean with covariance $S_t$.

**Discuss:** How would you adapt the EKF or UKF to a range-bearing sensor?

**Do:** In the maze notebook, find one heatmap where uncertainty grows and one where it shrinks.

<details><summary>Speaker notes</summary>

Give the Discuss a short open try, and ask what is different about the sensor. If no one connects it, ask what we assumed about the measurement in the plain Kalman filter. For the Do, ask teams to explain what in the map or the sensor made the uncertainty grow or shrink.

</details>

## Likelihood Ratios and Log-Odds

The **likelihood ratio** is $\Lambda(x) = p(x \mid H{=}1) / p(x \mid H{=}0)$. Odds update by multiplication:

$$
\frac{p(H{=}1 \mid x)}{p(H{=}0 \mid x)} = \Lambda(x) \cdot \frac{p(H{=}1)}{p(H{=}0)}.
$$

Taking logs turns the product into a sum: $\log \text{odds} = \log \Lambda(x) + \log \frac{\pi}{1-\pi}$. Independent evidence just adds up.

<!-- run: id=cs477-liascript-bayesianinference-7 viz=env setup=cs477-liascript-bayesianinference-4 -->
```python
def update_log_odds(lg_prior, log_lr):
    return lg_prior + log_lr

# Example: three independent pieces of evidence with LRs 3, 0.5, 2
pi = 0.1
lg_prior = math.log(pi/(1-pi))
log_lrs = [math.log(3), math.log(0.5), math.log(2)]
lg_post = lg_prior
for r in log_lrs:
    lg_post = update_log_odds(lg_post, r)
post = math.exp(lg_post) / (1 + math.exp(lg_post))
print("Posterior probability:", round(post,4))
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-bayesianinference-7) <!-- code-viz link -->

**Discuss:** Three pieces of evidence have ratios 3, 0.5 and 2. Will the belief go up or down overall?

**Do:** Change `pi` to `0.5` and rerun. What changes and what does not?

<details><summary>Speaker notes</summary>

Ask each team for a guess on the Discuss and a way to check it. After the Do, ask which quantities changed and which stayed the same, and why. Connect it to why systems add in log space.

</details>

## Checking and Reporting a Model

**Posterior predictive:** $p(x_{\text{new}} \mid \mathcal{D}) = \int p(x_{\text{new}} \mid \theta)\, p(\theta \mid \mathcal{D})\, d\theta$. Simulate new data from it and compare to what you observed. A systematic gap means the model is overconfident or wrong.

**Credible interval:** $p(a \le \theta \le b \mid \mathcal{D}) = 1-\alpha$. This is a probability statement about $\theta$ given the data. A frequentist confidence interval is a statement about a procedure over repeated samples.

**Workflow:**

1. Specify the likelihood and prior.
2. Update with Bayes' rule.
3. Decide with a loss, or predict with the posterior predictive.
4. Diagnose with checks, and vary the prior. If conclusions hold under several plausible priors they are robust. If not, report the dependence.

**Discuss:** You report a 95% credible interval and a friend reports a 95% confidence interval. What can each of you say about $\theta$?

**Do:** Pick a prior from the coin slide, change it, and note whether your conclusion survives.

<details><summary>Speaker notes</summary>

Let teams write one sentence for each interval. Most will write the same sentence for both, and that is the point to surface. Ask them to say which statement is a claim about the parameter and which is a claim about the procedure. Keep the discussion short.

</details>

## Wrap-Up

[[MC]]
What happens to the posterior probability if prevalence ($\pi$) decreases?
- ( ) It increases.
- (x) It decreases, even with the same sensitivity and specificity.
- ( ) It remains constant.
- ( ) It becomes 0.5.

[[MC]]
Which assumption enables Naive Bayes to simplify the joint likelihood?
- (x) Conditional independence given the class.
- ( ) Mutual exclusivity of features.
- ( ) Equal feature variances.
- ( ) Perfect correlation.

[[MC]]
If the robot's motion model becomes noisier (higher variance), what happens to the belief distribution?
- (x) It becomes wider and more uncertain.
- ( ) It collapses to a single point.
- ( ) It stays the same.
- ( ) It becomes uniform instantly.

**Discuss:** How can Naive Bayes work well in practice even when independence is violated?

**Do:** Work through the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-bayesianinference-practice.md): four complete programs (two coin examples, disease testing and the full chase game) with walkthroughs, and six exercises.

Further reading:

- Gelman et al., *Bayesian Data Analysis* (BDA3)
- Murphy, *Machine Learning: A Probabilistic Perspective*
- Bishop, *Pattern Recognition and Machine Learning*
- Thrun, Burgard and Fox, *Probabilistic Robotics* (Bayes filters, localization)

<details><summary>Speaker notes</summary>

If you only remember one thing, remember that every slide today was prior times likelihood, then normalize. The practice deck repeats it on coins, tests and the full game, and the exercises ask you to extend it to 2D localization.

</details>
