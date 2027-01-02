---
layout: textbook
permalink: /Tutorials/ProbabilityAndBayes
title: "CS477: Probability and Bayes' Rule by Hand"

info:
  coursenum: CS477
  eyebrow: "Tutorial"
  numbering: false
  objectives:
    - "Computed a conditional probability by shrinking the sample space"
    - "Computed a posterior with a head-count and with Bayes' rule"
    - "Explained the base-rate fallacy with numbers"
    - "Checked the update and a second test in Python"

tags:
  - probability
  - bayesian
  - assignment-companion
---

## Learning Goals

By the end of this page you can compute a conditional probability, work a Bayes problem with a head-count, and
explain why a "95% accurate" test can still leave a posterior near 50%. The class deck argues the intuition; this
page works the numbers.

## Conditional probability

$$P(A \mid B) = \frac{P(A \cap B)}{P(B)}.$$

Once you know $$B$$ happened, the universe shrinks to $$B$$. For two dice, $$P(\text{sum} = 8) = 5/36$$. Given the
first die is 3, six worlds remain and only (3, 5) sums to 8, so

$$P(\text{sum} = 8 \mid \text{first die} = 3) = \frac{1}{6}.$$

## Bayes' rule

$$P(H \mid E) = \frac{P(E \mid H)\, P(H)}{P(E)}, \qquad P(E) = \sum_i P(E \mid H_i)\, P(H_i).$$

The prior is the belief before the evidence, the likelihood is how well the hypothesis explains it, and the
posterior is the updated belief.

## A head-count

A disease affects 2% of people. A test has sensitivity $$P(+\mid D) = 0.95$$ and specificity
$$P(-\mid \lnot D) = 0.98$$, so the false-positive rate is $$P(+\mid \lnot D) = 0.02$$. Imagine 1,000 people:

| group | people | test positive |
|---|---|---|
| sick | 20 | $$0.95 \times 20 = 19$$ |
| healthy | 980 | $$0.02 \times 980 = 19.6$$ |

Total positives: $$19 + 19.6 = 38.6$$. Of those, 19 are sick:

$$P(D \mid +) = \frac{19}{38.6} \approx 0.492.$$

The test is 95% sensitive and 98% specific, yet a positive leaves you just under 50%. The healthy population is
large, so its 2% false positives almost match the true positives. That is the **base-rate fallacy**: ignoring the
prior.

## A second test

Yesterday's posterior becomes today's prior. Use 0.492:

$$P(D \mid ++) = \frac{0.95 \times 0.492}{0.95 \times 0.492 + 0.02 \times 0.508}
= \frac{0.4674}{0.4776} \approx 0.979.$$

A second positive moves the belief from 49% to 98%. Independent evidence compounds.

## The same in Python

```python
prior = 0.02
sens, spec = 0.95, 0.98

def posterior(prior, sens, spec):
    return (sens * prior) / (sens * prior + (1 - spec) * (1 - prior))

p1 = posterior(prior, sens, spec)
p2 = posterior(p1, sens, spec)
print("after one positive:", round(p1, 4))
print("after two positives:", round(p2, 4))
```

Output:

```
after one positive: 0.4922
after two positives: 0.9787
```

## You've succeeded when

- You can compute $$P(\text{sum} = 8 \mid \text{first die} = 3)$$ by shrinking the sample space.
- You can reproduce the 19 / 38.6 head-count and say why the posterior is near 50%.
- You can compute the posterior after a second positive.

## Try this

- Change the disease prevalence to 20% and recompute the head-count. How does the posterior move?
- Make the test perfect (sensitivity and specificity both 1). What is the posterior after one positive?

## Links

- [Probability Foundations class deck]({{ site.lia_viewer_url }}{{ site.raw_pages_url }}Activities/liascript-probabilityfoundations.md).
- [Diagnostic testing notebook](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/Bayesian_Diagnostic_Test_Belief_Updating.ipynb).
- [Assignment: Bayesian Inference and Naive Bayes]({{ site.baseurl }}/Assignments/BayesianInference): the same update
  appears in Stage 1 and the base-rate discussion in Stage 4.2b.
