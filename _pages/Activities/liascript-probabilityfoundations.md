<!--
author:   William M. Mongan
language: en
narrator: US English Male
comment:  Render via https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-probabilityfoundations.md
import:   https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md
link:     https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-5
           https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap
-->

# Probability Foundations for AI: Uncertainty, Conditioning, and Bayes Intuition

Logic breaks when the world gets noisy. Sensors lie, symptoms are ambiguous, and an email is only *probably* spam. Today we build the probability toolkit that the rest of the course uses: the axioms, conditional probability, independence, expectation and a first look at Bayes' rule.

**By the end of today you can:**

- State the three axioms and use complement, inclusion-exclusion and total probability
- Compute a conditional probability by shrinking the sample space
- Say when two events are independent, and what conditional independence buys us
- Compute an expected value and use it to make a decision
- Work a Bayes' rule problem with head-counts and explain the base-rate fallacy

<details><summary>Speaker notes</summary>

An AI agent keeps numbers about everything it cannot see directly, and updates them as evidence arrives. Probability is the bookkeeping that keeps those numbers consistent. Today is the foundation, and most of the later weeks lean on it.

</details>

## How Today Runs

| Part | What your team does |
|---|---|
| Calibrated belief | Give one probability and defend it |
| The axioms | Check a claim against each axiom |
| Conditional probability | Compute one update from a table |
| Bayes' Rule | Run the diagnostic test by hand |

**Do:** Move to your team and rotate roles (Manager, Recorder, Presenter, Reflector). The Recorder keeps the team's running counts for the test.

<details><summary>Speaker notes</summary>

The plan is the shape of the meeting, not a minute-by-minute script. Let a team that is productive stay on a part a little longer.

</details>

## Notebooks

**Diagnostic testing and belief updating**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/Bayesian_Diagnostic_Test_Belief_Updating.ipynb)

**Maximum likelihood from first principles**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/MLE_From_First_Principles_Worked_Examples.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-mle-from-first-principles-worked-examples-1): [cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-mle-from-first-principles-worked-examples-1) [cell 3](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-mle-from-first-principles-worked-examples-3) [cell 4](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-mle-from-first-principles-worked-examples-4) [cell 5](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-mle-from-first-principles-worked-examples-5) [cell 6](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-mle-from-first-principles-worked-examples-6) [cell 7](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-mle-from-first-principles-worked-examples-7) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-mle-from-first-principles-worked-examples-8) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-mle-from-first-principles-worked-examples-9) [cell 10](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-mle-from-first-principles-worked-examples-10) [cell 11](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-mle-from-first-principles-worked-examples-11) <!-- code-viz link -->

**Discuss:** Skim the headings in the first notebook. Which part do you expect to be hardest?

**Do:** Open the diagnostic notebook in a tab for the Bayes slides.

<details><summary>Speaker notes</summary>

We use the first notebook at the end of class. The MLE notebook comes back when we reach logistic regression, so keep the link.

</details>

## Probability as Calibrated Belief

"There is a 30% chance of rain" does not mean today happens 30 times. It is a **degree of belief**: across many days when you announce 30%, it should rain on about 3 in 10.

**Discuss:** If a forecaster says 30% every day for a year and it rains on 90 days, were they well calibrated? What if it rained on 200?

**Do:** Write one probability you hold today, such as passing a quiz, and say what evidence would change it.

<details><summary>Speaker notes</summary>

I want them to see probability as a tool for belief and evidence, not only a count of coin flips. That framing is what makes Bayes natural later.

</details>

## The Three Axioms

For events $A, B$ in a sample space $\Omega$:

1. $0 \le P(A) \le 1$
2. $P(\Omega) = 1$
3. If $A$ and $B$ are mutually exclusive, $P(A \cup B) = P(A) + P(B)$

Three consequences follow in one line each:

- **Complement:** $P(\lnot A) = 1 - P(A)$
- **Inclusion-exclusion:** $P(A \cup B) = P(A) + P(B) - P(A \cap B)$
- **Total probability:** if the $B_i$ partition $\Omega$, then $P(A) = \sum_i P(A \mid B_i)\,P(B_i)$

Total probability averages $A$ over every way the world could be. We will sum over hidden states this way all semester.

**Discuss:** Why do we subtract $P(A \cap B)$ in inclusion-exclusion?

**Do:** Roll two dice. Find $P(\text{at least one 6})$ with inclusion-exclusion, then with the complement.

<details><summary>Speaker notes</summary>

Let teams work in their own way first. If two teams disagree, send them back to listing the outcomes. Listen for teams that reach for the complement on their own, and ask why they chose it. The goal is to build the habit of trying the complement whenever "at least one" appears.

</details>

## Conditional Probability

$$
P(A \mid B) = \frac{P(A \cap B)}{P(B)} \qquad (P(B) > 0)
$$

Read it as a zoom. Once we learn $B$ happened, the universe shrinks to $B$, and we measure $A$ inside it.

Example: $P(\text{sum} = 8 \mid \text{first die} = 3)$.

1. Unconditioned, $P(\text{sum}=8) = 5/36$.
2. Given the first die is 3, six equally likely worlds remain: (3,1) through (3,6).
3. Only (3,5) sums to 8, so the answer is $1/6$.

The product rule is $P(A \cap B) = P(A \mid B) P(B)$. Chaining it gives the chain rule, the idea behind Bayesian networks and language models:

$$
P(A, B, C) = P(A)\,P(B \mid A)\,P(C \mid A, B).
$$

**Discuss:** Evidence moved the answer from about 0.14 to about 0.17. Does that make sense?

**Do:** Find $P(\text{sum} = 8 \mid \text{first die} = 1)$.

<details><summary>Speaker notes</summary>

Ask for the Discuss answer before the Do. For the Do, watch for students who divide by 36 instead of by the size of the shrunken universe. Have them sketch the six remaining worlds. Then ask what kind of evidence could change the answer by more than a nudge.

</details>

## Independence

$A$ and $B$ are **independent** when $P(A \cap B) = P(A)P(B)$, which is the same as $P(A \mid B) = P(A)$. Learning $B$ tells you nothing about $A$.

**Conditional independence** is $P(A, B \mid C) = P(A \mid C) P(B \mid C)$. Fever and cough are correlated, but once we know the patient has the flu they become (approximately) independent. This one assumption turns an exponential joint table into a product of small ones. It is the whole idea behind Naive Bayes.

**Discuss:** Dice are independent. Why are the symptoms of one disease not?

**Do:** Name two events in your own life that are dependent, and a third event that would make them conditionally independent.

<details><summary>Speaker notes</summary>

Let them argue the Discuss before you say anything. Push them to name what the symptoms have in common, then connect that to what we condition on. Mention that Naive Bayes makes a strong assumption of this kind, and tell them we will test it later.

</details>

## Random Variables and Expectation

A **random variable** $X$ assigns a number to each outcome. Its expectation and variance are

$$
\mathbb{E}[X] = \sum_x x \, P(X = x), \qquad \mathrm{Var}(X) = \mathbb{E}\big[(X - \mathbb{E}[X])^2\big].
$$

A raffle ticket costs \$2 and wins \$50 with probability $0.03$.

1. $\mathbb{E}[\text{winnings}] = 50 \times 0.03 + 0 \times 0.97 = 1.50$
2. Net value is $1.50 - 2.00 = -0.50$, so a rational agent declines.

Learning algorithms minimize an expected loss, and RL agents maximize an expected return.

**Discuss:** What would the prize have to be for the ticket to break even?

**Do:** Compute the break-even prize, then the expected net value if the price is \$1.

<details><summary>Speaker notes</summary>

Maximizing expected utility is the formal core of "rational agent". Expectation is the quiet workhorse of the course, so make sure everyone can do the raffle by hand.

</details>

---

**Day 1 ends here.** You have the axioms, conditioning, and expectation. Day 2 turns them into Bayes' rule and the code that updates a belief.

---

## Bayes' Rule

Flip the product rule:

$$
\underbrace{P(H \mid E)}_{\text{posterior}} \;=\; \frac{\overbrace{P(E \mid H)}^{\text{likelihood}} \; \overbrace{P(H)}^{\text{prior}}}{\underbrace{P(E)}_{\text{evidence}}}
$$

- **Prior:** belief before the evidence.
- **Likelihood:** how well the hypothesis explains the evidence.
- **Posterior:** the prior, reweighted by explanatory power.

A disease affects 1% of people. A test has $P(+\mid D) = 0.9$ and $P(+\mid \lnot D) = 0.05$. You test positive. What is $P(D \mid +)$?

1. Imagine 1,000 people: about 10 sick and 990 healthy.
2. Of the 10 sick, $0.9 \times 10 = 9$ test positive.
3. Of the 990 healthy, $0.05 \times 990 = 49.5$ test positive.
4. Total positives are $58.5$, and 9 of them are sick.
5. $P(D \mid +) = 9 / 58.5 \approx 0.15$.

**Discuss:** The test is "90% accurate" and a positive leaves you at 15%. Where did the other 85% come from?

**Do:** Change the head-count to 10,000 people. Does the answer change?

<details><summary>Speaker notes</summary>

Make teams commit to a number before they see the head-count. Most will guess near 90%. Let them find the gap themselves, then ask which group of people the positive tests mostly came from. The Do should take a minute. Listen for the phrase "base rate" and use it when it comes up. This pays off in medicine, security screening and any classifier applied to rare events.

</details>

## Bayes in Code

<!-- run: id=cs477-liascript-probabilityfoundations-1 viz=env -->
```python
prior = 0.01          # P(D)
sens  = 0.90          # P(+|D)
fpr   = 0.05          # P(+|~D)

evidence  = sens * prior + fpr * (1 - prior)      # P(+), total probability
posterior = sens * prior / evidence               # Bayes' rule
print(f"P(+)      = {evidence:.4f}")
print(f"P(D | +)  = {posterior:.4f}")             # ~0.1538

# Evidence compounds: a SECOND independent positive test?
prior2 = posterior
evidence2  = sens * prior2 + fpr * (1 - prior2)
print(f"P(D | ++) = {sens * prior2 / evidence2:.4f}")   # ~0.7660
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-probabilityfoundations-1) <!-- code-viz link -->

**Discuss:** Yesterday's posterior becomes today's prior. What does the last line of output tell you about a second positive test?

**Do:** Run it, then set `prior = 0.2` and predict the output before you rerun.

<details><summary>Speaker notes</summary>

Have students write down their prediction for the `prior = 0.2` run before they execute it. Ask what they would expect a third positive test to do. Tell them this loop, run once per sensor reading, is the Bayes filter we build for localization in the next module.

</details>

## Where This Goes Next

| This week's idea | Where it comes back |
|---|---|
| Total probability | HMM forward algorithm, localization |
| Conditional independence | Naive Bayes, Bayesian networks |
| Bayes' rule | Bayesian inference, the chase game |
| Expectation | Regression loss, RL return |
| Likelihood | Maximum likelihood, logistic regression, GMMs |

A test is 90% sensitive with a 5% false-positive rate, and the condition affects 1% of the population. Why is $P(\text{disease} \mid +)$ only about 15%?

[( )] The test's sensitivity is too low for inference.
[(X)] The healthy population is so large that its 5% false positives outnumber the true positives.
[( )] The events are not independent.
[( )] The calculation violates the axioms.

$P(A \mid B) = P(A)$ tells us that...

[( )] $A$ and $B$ are mutually exclusive.
[( )] $B$ causes $A$.
[(X)] $A$ and $B$ are independent: observing $B$ does not change belief in $A$.
[( )] $P(B) = 1$.

**Discuss:** Spam filters, fraud detectors and airport screening all hunt for rare events. Using base-rate reasoning, explain why "99% accurate" systems can still produce mostly false alarms, and who bears the cost.

**Do:** Write your answer in three sentences and trade with another team.

**You've succeeded when** your three sentences show the prior, the likelihood, and the updated belief.

<details><summary>Speaker notes</summary>

This is the question I want them to keep. The math is the easy half. The harder half is who pays when the false alarms are people.

</details>

## Reflection

Take five minutes and write one sentence for each of these.

- **Personal.** What idea from today changed how you think about a probability you use every day?
- **Technical.** What is one question you still have about conditioning and Bayes' rule?
- **Societal.** Who benefits and who is affected by a medical or insurance decision that turns on a base rate?

**Do:** Post your three sentences in the team chat before you leave.

<details><summary>Speaker notes</summary>

Collect the personal line informally. The point is that the technical work connects to a system they already use and to a decision that lands on someone else.

</details>
