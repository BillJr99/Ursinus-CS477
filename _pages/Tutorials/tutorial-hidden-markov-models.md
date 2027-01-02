---
layout: textbook
permalink: /Tutorials/HiddenMarkovModels
title: "CS477: Hidden Markov Models by Hand and with hmmlearn"

info:
  coursenum: CS477
  eyebrow: "Tutorial"
  numbering: false
  objectives:
    - "Computed the Viterbi recursion by hand on the umbrella sequence and recovered the most likely weather path"
    - "Explained what the forward and backward algorithms compute and how smoothing combines them"
    - "Fit and decoded a hidden Markov model with hmmlearn's CategoricalHMM and GaussianHMM"
    - "Read a transition matrix and an emission matrix and said what each entry means"

tags:
  - hmm
  - probabilistic-models
  - assignment-companion
---

## Learning Goals

By the end of this page you can run Viterbi by hand on a short sequence, say what forward and backward
compute, and fit the same model with `hmmlearn`. The full derivations and the longer exercises live in the
[MDP, HMM and Bandit practice deck]({{ site.lia_viewer_url }}{{ site.raw_pages_url }}Activities/liascript-mdphmmbandits-practice.md); this
page is the short worked path.

## The umbrella model

Two hidden states, Sunny (S) and Rainy (R). Two observations, Umbrella (U) and No Umbrella (U-bar).

- Start: $$\pi_S = \pi_R = 0.5$$
- Transitions: $$a_{SS} = 0.7$$, $$a_{SR} = 0.3$$, $$a_{RS} = 0.4$$, $$a_{RR} = 0.6$$
- Emissions: $$b_S(U) = 0.1$$, $$b_S(\bar U) = 0.9$$, $$b_R(U) = 0.8$$, $$b_R(\bar U) = 0.2$$

We see $$O = (U, U, \bar U)$$. What was the weather?

## Viterbi by hand

Viterbi keeps a score $$\delta_t(j)$$, the best story that ends in state $$j$$ at time $$t$$, and a backpointer
$$\psi_t(j)$$. Start with the first observation:

$$\delta_1(S) = 0.5 \cdot 0.1 = 0.05, \qquad \delta_1(R) = 0.5 \cdot 0.8 = 0.40$$

For each later step, take the best predecessor, multiply by the transition, then by the emission:

$$\delta_2(S) = \max\{0.05 \cdot 0.7,\ 0.40 \cdot 0.4\} \cdot 0.1 = 0.16 \cdot 0.1 = 0.016 \quad (\text{from R})$$

$$\delta_2(R) = \max\{0.05 \cdot 0.3,\ 0.40 \cdot 0.6\} \cdot 0.8 = 0.24 \cdot 0.8 = 0.192 \quad (\text{from R})$$

$$\delta_3(S) = \max\{0.016 \cdot 0.7,\ 0.192 \cdot 0.4\} \cdot 0.9 = 0.0768 \cdot 0.9 = 0.0691$$

$$\delta_3(R) = \max\{0.016 \cdot 0.3,\ 0.192 \cdot 0.6\} \cdot 0.2 = 0.1152 \cdot 0.2 = 0.0230$$

The best final state is S, so the path ends Sunny. Both last-step backpointers come from R:
$$\psi_3(S) = \psi_3(R) = R$$. Following them back gives $$S \leftarrow R \leftarrow R$$. The most likely weather is
**Rainy, Rainy, Sunny**.

The per-day filtering guess agrees here. The forward scores at day 3 are
$$\alpha_3 = [0.0857,\ 0.0256]$$, which normalize to $$[0.770,\ 0.230]$$, so the most likely state on day 3 is
also Sunny. The two methods can differ: Viterbi picks the best joint path, while filtering picks the best state
on each day separately. A state can be likely on its own and still not sit on the best path.

### Where they differ

Take $$A = \begin{bmatrix}0.1 & 0.9\\ 0.5 & 0.5\end{bmatrix}$$,
$$B = \begin{bmatrix}0.3 & 0.7\\ 0.5 & 0.5\end{bmatrix}$$, $$\pi = [0.4,\ 0.6]$$, and $$O = [0, 0, 0]$$. A run
gives:

- Viterbi path: **[1, 0, 1]** (delta = [[0.12, 0.30], [0.045, 0.075], [0.01125, 0.02025]])
- per-day filtering: **[1, 1, 1]** (marginals [0.2857, 0.7143], [0.2736, 0.7264], [0.2777, 0.7223])

They disagree on day 2: filtering says state 1 (probability 0.726), but the best joint path says state 0, because
the path through state 0 sets up the final state 1 better than staying in state 1 does.

## Forward and backward

Forward filtering gives the likelihood of the prefix, $$\alpha_t(k) = p(O_1, \dots, O_t, X_t = k)$$:

$$\alpha_{t+1}(j) = \Big[\sum_i \alpha_t(i)\, a_{ij}\Big]\, b_j(O_{t+1}).$$

Backward gives the likelihood of the suffix, $$\beta_t(i) = p(O_{t+1}, \dots, O_T \mid X_t = i)$$:

$$\beta_t(i) = \sum_j a_{ij}\, b_j(O_{t+1})\, \beta_{t+1}(j).$$

Smoothing combines them: $$p(X_t = k \mid O_{1:T}) \propto \alpha_t(k)\, \beta_t(k)$$. Forward replaces Viterbi's
maximum with a sum, so it answers "how likely is the data and this state?" rather than "what is the single best
path?". The worked tables and the smoothing exercise are in the
[practice deck]({{ site.lia_viewer_url }}{{ site.raw_pages_url }}Activities/liascript-mdphmmbandits-practice.md).

## The same model in hmmlearn

`hmmlearn` fits the parameters with Baum-Welch (EM). For a single categorical observation per step, use
`CategoricalHMM`. First set the parameters by hand and check the hand-computed path:

```python
import numpy as np
from hmmlearn import hmm

# Rows: Sunny, Rainy. Columns: Umbrella, No Umbrella.
pi = np.array([0.5, 0.5])
A = np.array([[0.7, 0.3], [0.4, 0.6]])
B = np.array([[0.1, 0.9], [0.8, 0.2]])

model = hmm.CategoricalHMM(n_components=2, n_iter=100, random_state=0)
model.startprob_ = pi
model.transmat_ = A
model.emissionprob_ = B

# The hand example: Umbrella, Umbrella, No Umbrella.
seq = np.array([[0], [0], [1]])
print("Viterbi path:", model.predict(seq))                    # [1 1 0]
print("Sequence log-likelihood:", round(float(model.score(seq)), 4))
```

Output:

```
Viterbi path: [1 1 0]
Sequence log-likelihood: -2.1949
```

Now fit the same model from data instead of setting it by hand. The row order of a fitted model is arbitrary,
so compare the pattern, not the row index:

```python
rng = np.random.default_rng(0)
n = 1000
z = np.zeros(n, dtype=int); x = np.zeros(n, dtype=int)
z[0] = rng.choice(2, p=pi); x[0] = rng.choice(2, p=B[z[0]])
for t in range(1, n):
    z[t] = rng.choice(2, p=A[z[t-1]])
    x[t] = rng.choice(2, p=B[z[t]])

fit = hmm.CategoricalHMM(n_components=2, n_iter=100, random_state=0)
fit.fit(x.reshape(-1, 1))
print("Fitted transitions:\n", np.round(fit.transmat_, 3))
print("Fitted emissions:\n", np.round(fit.emissionprob_, 3))
```

Output:

```
Fitted transitions:
 [[0.492 0.508]
 [0.729 0.271]]
Fitted emissions:
 [[0.387 0.613]
 [0.436 0.564]]
```

The fitted transition matrix has the same pattern as the model that generated the data, with the two state rows
swapped.

For a continuous observation, use `GaussianHMM` and pass a column vector. The
[HMM Viterbi notebook](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/HMM_Viterbi_Colab.ipynb)
and the [image-recognition notebook](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/HMM_Image_Recognition_From_Scratch.ipynb)
run the same ideas on larger sequences.

## You've succeeded when

- You can compute $$\delta_3(S)$$ and $$\delta_3(R)$$ for the umbrella sequence without looking at the tables.
- You can say, in one sentence, the difference between Viterbi and forward.
- You can fit a `CategoricalHMM` and read its `transmat_` and `emissionprob_`.

## Try this

- Change the observation sequence to $$(U, \bar U, U)$$ and recompute the Viterbi path by hand before you run it.
- Fit the `CategoricalHMM` on a longer sequence you generate, and compare its transition matrix with the one you
  started from.

## Links

- [MDP, HMM and Bandit practice deck]({{ site.lia_viewer_url }}{{ site.raw_pages_url }}Activities/liascript-mdphmmbandits-practice.md): the
  full Viterbi derivation, forward-backward tables and exercises.
- [HMM Viterbi notebook](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/HMM_Viterbi_Colab.ipynb).
- [Assignment: Modeling Sequential Data with Hidden Markov Models]({{ site.baseurl }}/Assignments/HMMModeling):
  Stages 2 and 3 use the hand algorithms; Stage 4 uses `hmmlearn`.
