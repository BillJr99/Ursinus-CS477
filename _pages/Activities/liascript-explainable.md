<!--
author:   William M. Mongan
language: en
narrator: US English Male
comment:  Render via https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-explainable.md
import:   https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md
link:     https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-6
           https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap
-->

# Explainable and Responsible AI: Shapley Values, Fairness, and Governance

A model that is accurate but cannot say why it decided something is hard to trust, debug, or defend. Today we build the math for explaining one prediction (Shapley values), then ask what it takes to use a model responsibly.

**By the end of today you can:**

- Say why we want explanations: trust and debugging, regulation, and safety and ethics
- Compute a Shapley value and name its four axioms
- Choose a baseline for the coalition value and say when the choice matters
- Explain why exact Shapley values are expensive and name a faster method
- Check an explanation for faithfulness and stability
- Measure group fairness and name the stages where you can intervene
- Say what a model card and human review add to governance

**Roles:** Manager, Recorder, Presenter, Reflector. The Recorder keeps one running list of which features each explanation blames.

**Today's plan:**

1. Why explanations matter, and the local versus global split.
2. Shapley values: players, coalitions, the four axioms.
3. Baselines, exact versus approximate computation, and the code.
4. Faithfulness and stability checks, then fairness metrics.
5. Governance: model cards, privacy and human review.

<details><summary>Speaker notes</summary>

This is our last content unit, and it asks the question that comes after "does it work": can we say why, and is it fair? We go from theory to algorithm to diagnostics to policy. Keep the credit-scoring notebook open, because the code on the slides is the same idea in small form.

</details>

## Conventions and a First Cell

- $f:\mathbb{R}^d \to \mathbb{R}$ is the prediction function (a score or logit).
- A data point is $x \in \mathbb{R}^d$, with features indexed by $N = \{1,\dots,d\}$.
- For a subset $S \subseteq N$, $x_S$ is $x$ restricted to the features in $S$.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/ExplainableAI_Shapley_From_Scratch_CreditNN.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-explainableai-shapley-from-scratch-creditnn-1): [cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-explainableai-shapley-from-scratch-creditnn-1) [cell 3](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-explainableai-shapley-from-scratch-creditnn-3) [cell 5](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-explainableai-shapley-from-scratch-creditnn-5) [cell 6](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-explainableai-shapley-from-scratch-creditnn-6) [cell 7](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-explainableai-shapley-from-scratch-creditnn-7) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-explainableai-shapley-from-scratch-creditnn-8) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-explainableai-shapley-from-scratch-creditnn-9) [cell 10](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-explainableai-shapley-from-scratch-creditnn-10) [cell 11](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-explainableai-shapley-from-scratch-creditnn-11) [cell 12](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-explainableai-shapley-from-scratch-creditnn-12) <!-- code-viz link -->

<!-- run: id=cs477-liascript-explainable-1 viz=env -->
```python
import numpy as np
np.set_printoptions(precision=4, suppress=True)
print("Explainability utilities loaded.")
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-explainable-1) <!-- code-viz link -->

**Do:** Run the cell, then open the Colab notebook and run its first cell too.

<details><summary>Speaker notes</summary>

Nothing to compute yet. This is only the setup that the next cells use. The notation matters, though: S is a subset of features, and x sub S is the part of the input we keep.

</details>

## Why Explain?

- **Trust and debugging:** find spurious correlations and data leakage.
- **Regulation:** a right to explanation, model risk governance, auditability.
- **Safety and ethics:** detect harmful bias and enable human oversight.

**Model-agnostic** methods treat the model as a black box: change the inputs and watch the outputs. A **local** explanation covers one instance, and a **global** explanation summarizes across the data.

**Discuss:** Name a decision you would want explained if a model made it about you. Is that local or global?

**Do:** Pick one of the three motivations and give a case where its absence would cause real harm.

<details><summary>Speaker notes</summary>

Let several students answer before you add examples of your own. Ask each team what its examples have in common, and whether the explanation they want is about one prediction or about the model overall. If teams run out of cases, ask what the harm would have been and who would have noticed.

</details>

## Features as Players in a Game

Treat the features as **players** in a cooperative game. The value $v(S)$ of a coalition $S$ is the model output when only the features in $S$ are present and the others are "missing."

The **Shapley value** of feature $i$ is its average marginal contribution over all coalitions:

$$
\phi_i(v) = \sum_{S\subseteq N\setminus\{i\}} \frac{|S|!(d-|S|-1)!}{d!} \big[ v(S\cup\{i\}) - v(S) \big].
$$

**Discuss:** Why average over all coalitions instead of adding features in one fixed order?

**Do:** With two features $a$ and $b$, list all the orders in which they can join, and write the marginal contribution of $a$ in each.

<details><summary>Speaker notes</summary>

Give pairs time with the two-feature exercise and check that they list every order. Ask them to say in words what each number measures before moving on. For the Discuss question, ask for a concrete case where the order matters. The weights in the formula are the bridge back to the orders; connect them after students have done the exercise.

</details>

## The Four Axioms

Shapley values satisfy these properties, and they are the only attribution that does:

- **Efficiency:** $\sum_i \phi_i = v(N) - v(\emptyset)$. The credit adds up to the whole change in output.
- **Symmetry:** identical contributors receive equal credit.
- **Dummy (null) player:** if $v(S\cup\{i\}) = v(S)$ for all $S$, then $\phi_i=0$.
- **Additivity:** explanations add over sums of games.

**Discuss:** Which axiom would you drop if you needed to explain only the ranking of the features, and not their total?

**Do:** Say in plain words what a feature with $\phi_i=0$ tells you about the model.

<details><summary>Speaker notes</summary>

Take a few answers to the Discuss question and ask each speaker to name the axiom and say what would break. For the Do, ask for one sentence of plain words and one example. Efficiency is the one students use most, and we check it numerically on a later slide.

</details>

## Choosing the Coalition Value

Two common ways to define $v(S)$ for prediction function $f$ at instance $x$:

- **Conditional expectation (observational):** $v(S) = \mathbb{E}[f(X) \mid X_S = x_S]$.
- **Marginal baseline (interventional):** $v(S) = \mathbb{E}_{X_{\bar{S}}}[f(x_S, X_{\bar{S}})]$.

The choice affects faithfulness when features are **dependent**. Conditional baselines preserve the relationships between features, but they need a generative model to compute.

**Discuss:** Income and credit limit are correlated. What impossible inputs can a marginal baseline create?

**Do:** Say which baseline you would pick for a model with almost independent features, and why.

<details><summary>Speaker notes</summary>

Ask students to build one example input by hand before they answer, then ask whether it could occur in real data. For the baseline choice, ask for the reason along with the choice. The quiz at the end of the deck revisits this idea.

</details>

## Exact and Approximate Computation

Exact Shapley values need $O(2^d)$ model evaluations. For 30 features that is over a billion. The usual shortcuts:

- **Sampling:** average marginal contributions over random permutations.
- **KernelSHAP:** a weighted linear regression that matches the Shapley constraints.
- **TreeSHAP:** polynomial time for tree ensembles, by dynamic programming.
- **DeepSHAP and GradientSHAP:** backpropagate attributions using reference distributions.

**Discuss:** Why does a tree ensemble allow an exact fast algorithm when a neural net does not?

**Do:** Estimate how long exact Shapley would take for $d=40$ if one evaluation takes a millisecond.

<details><summary>Speaker notes</summary>

Ask for a guess at the time before they calculate, then have them show the arithmetic. For the Discuss question, ask what information a tree stores that a neural network does not. Check that nobody confuses the number of features with the number of subsets.

</details>

## Code: Monte Carlo Shapley

The sampling method in a few lines. Each random permutation adds features one at a time, starting from a baseline, and credits each feature with the change it causes.

<!-- run: id=cs477-liascript-explainable-2 viz=env -->
```python
import itertools, math, numpy as np

def monte_carlo_shapley(f, x, baseline, M=200, rng=None):
    rng = np.random.default_rng(rng)
    d = len(x)
    phi = np.zeros(d)
    for _ in range(M):
        pi = rng.permutation(d)
        x_curr = baseline.copy()
        prev = f(x_curr)
        for j in pi:
            x_next = x_curr.copy()
            x_next[j] = x[j]
            val = f(x_next)
            phi[j] += (val - prev)
            x_curr, prev = x_next, val
    return phi / M

# Example f: weighted sum with ReLU
w = np.array([0.7,-0.6,0.4,0.2])
def f_relu(x): return np.maximum(0, w @ x)
x = np.array([1.0, 0.0, 2.0, -1.0])
baseline = np.zeros_like(x)
phi = monte_carlo_shapley(f_relu, x, baseline, M=1000, rng=0)
print("Approx Shapley:", np.round(phi,3), "Sum:", np.round(phi.sum(),3), "Output shift:", f_relu(x)-f_relu(baseline))
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-explainable-2) <!-- code-viz link -->

**Discuss:** Why should the attributions sum to the output shift? Which axiom is that?

**Do:** Run it with `M=10`, then `M=1000`. What happens to the sum compared with the output shift?

<details><summary>Speaker notes</summary>

Collect predictions on the board before anyone runs the cell. Ask students to name the axiom out loud and say where it shows in the code. Compare the two runs side by side and ask what they notice about the sum and about the individual values.

</details>

## In Practice: The Credit Scoring Notebook

The notebook builds a small credit scoring network and computes Shapley attributions from first principles, then compares them with **KernelSHAP** or **GradientSHAP**.

1. Train the network on tabular credit features.
2. Choose a **background** dataset (for example, k-medoids or a training subset).
3. Compute local Shapley vectors $\phi(x)$ for selected applicants.
4. Aggregate to **global importance** with $\mathbb{E}[|\phi_i(x)|]$.
5. Plot beeswarm or force plots and check them against domain knowledge.

```python
import shap
import numpy as np
# X_train, model fitted earlier; choose a background sample
background = shap.sample(X_train, 200, random_state=0)
explainer = shap.KernelExplainer(model.predict, background)
phi = explainer.shap_values(X_test[:10], nsamples=300)
# Visualization calls in Colab (force, beeswarm) can be added as needed.
print(np.array(phi).shape)
```

Use backgrounds that reflect the population. For trees, prefer `TreeExplainer`. For deep nets, consider `DeepExplainer` or GradientSHAP with suitable baselines.

**Discuss:** Why would a poor background sample make the attributions unstable?

**Do:** In the notebook, compare your from-scratch values with KernelSHAP for the same applicant.

<details><summary>Speaker notes</summary>

Ask what the background sample represents before students answer, and listen for answers about the population. Matching the from-scratch values to a library is our correctness check, and it is the habit I want you to keep. If the values differ, have students look for the cause before asking you.

</details>

## Are the Explanations Any Good?

An explanation can look convincing and still be wrong. Check it:

- **Sanity check:** randomize the model's weights. The explanations should degrade.
- **Ablation:** remove the top-$k$ features. Performance should fall more than when you remove random ones.
- **Stability:** small input changes should not swing the attributions, unless the decision boundary is highly nonlinear.

Which baseline choice can distort Shapley values under **strong feature dependence**?

[(X)] Independent marginal baseline $\mathbb{E}_{X_{\bar{S}}}[f(x_S, X_{\bar{S}})]$
[( )] Conditional $\mathbb{E}[f(X)\mid X_S=x_S]$
[( )] Neither baseline has any effect

**Discuss:** An explanation method gives the same output when the model's weights are random. What does that tell you?

**Do:** Write the three-line test you would run for stability.

<details><summary>Speaker notes</summary>

Give pairs a minute with the sanity-check question and ask what conclusion they would draw from the result. For the test, ask them to write the three steps in order and say what number they would compare. This is the sanity check from the literature on saliency maps.

</details>

## Fairness: Concepts and Metrics

- **Group fairness:** demographic parity, equalized odds, equal opportunity.
- **Individual fairness:** similar individuals get similar predictions.
- **Calibration:** predicted probabilities match observed frequencies.

Two metrics:

$$
\mathrm{DP} = |\Pr(\hat{Y}{=}1\mid A{=}0) - \Pr(\hat{Y}{=}1\mid A{=}1)|
$$

**Demographic parity difference** is the gap in positive rates between groups $A=0$ and $A=1$. The **equalized odds gap** is the difference in true-positive and false-positive rates across groups.

You can intervene **before** training (reweighing), **during** training (fairness constraints), or **after** (threshold adjustment).

**Discuss:** Can a model satisfy demographic parity and still be unfair to individuals? Give an example.

**Do:** A model approves 60% of group 0 and 45% of group 1. Compute DP.

<details><summary>Speaker notes</summary>

Let students attempt the calculation and show the subtraction. For the Discuss question, ask for a concrete example, not a yes or no. Listen for students who treat one metric as the definition of fairness, and ask what the metric leaves out. These metrics can also conflict with each other, so choosing one is a policy decision as well as a math one.

</details>

## Privacy, Safety, and Governance

- **Data governance:** lineage, retention, consent, access control.
- **Differential privacy** $(\varepsilon,\delta)$: bounds the influence of any one record.
- **Robustness and security:** monitor distribution shift, know adversarial examples, red-team.
- **Model cards and data sheets:** intended use, limitations, performance on slices.
- **Human review** for high-risk decisions.
- **Change management:** version the models and the explanation pipelines, and keep audit trails.

**Discuss:** Who should be able to overturn an automated credit decision, and how would they know it was wrong?

**Do:** List three things a model card for a credit model must say.

<details><summary>Speaker notes</summary>

Let teams draft their lists before you offer any items. For the Discuss question, listen for who has authority and how the person affected would learn of the decision. Governance is the part that outlasts the code: who reviews, what triggers a review, and what gets logged.

</details>

## Check: Axioms and Baselines

Exact Shapley values by hand and in code, plus a fairness calculation: [the explainable AI tutorial](https://www.billmongan.com/Ursinus-CS477/Tutorials/ExplainableFairness).

Efficiency says the Shapley values:

[( )] are all equal
[(X)] sum to $v(N)-v(\emptyset)$
[( )] sum to $v(N)$
[( )] are always positive

A marginal baseline can create impossible inputs when features are:

[( )] independent
[(X)] strongly dependent
[( )] binary
[( )] normalized

<details><summary>Speaker notes</summary>

The first answer is the accounting identity students will check in code; the second is the reason background choice matters in practice.

</details>

## Case Study: Credit Scoring

1. **Define** the use case and fairness constraints (for example, equal opportunity).
2. **Measure** group metrics on validation slices and compare them with your thresholds.
3. **Explain** decisions locally with Shapley values, and find the top drivers per group.
4. **Mitigate** with reweighing or constraint tuning, then **re-explain** to check that disparate impact fell.
5. **Govern** with documentation, human-review triggers, and ongoing monitoring.

**Discuss:** Why re-explain after mitigation instead of only re-measuring the metric?

**You've succeeded when:** you can compute one Shapley value by hand and reproduce it with your Monte Carlo code within sampling noise.

**Do:** Choose one exercise below and start it before next class.

**Exercises:**

1. Implement Monte Carlo Shapley on a logistic model and compare it with KernelSHAP.
2. Evaluate fairness metrics across sensitive attributes and propose mitigations.
3. Test explanation stability under small Gaussian noise on the inputs.
4. Create a **model card** summarizing use, risks, and monitoring plans for the credit model.

Notebook: [Shapley Values - Credit Scoring NN (From Scratch)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/ExplainableAI_Shapley_From_Scratch_CreditNN.ipynb)

<details><summary>Speaker notes</summary>

Ask students what could change between the before and after versions besides the metric. Have them say what they would look at in the explanation, not just in the metric. When teams pick an exercise, check that they name what they will measure before they start.

</details>

## Reflection

- **Personal:** When would you want an explanation before accepting a decision about you?
- **Technical:** Which check (ablation, stability or sanity) would you run first on a new explainer?
- **Societal:** Who should be able to audit a model that decides loans, jobs or grades?
