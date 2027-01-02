<!--
author:   William M. Mongan
language: en
narrator: US English Male

comment: Render with https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-mdphmmbandits-practice.md

import: https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md

link:   https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-4
        https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap
-->

# Markov Decision Processes, HMMs and Bandits: Practice and Going Further

This deck goes with the in-class [MDP, HMM and bandit](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-mdphmmbandits.md) slides. Work through it after class, at your own pace: the Colab notebooks, the quiz questions and the exercises. Attempt them before the related assignments.

---

## Open Colab: Markov Chains (Foundations)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/Markov_Chain_Tutorial.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-markov-chain-tutorial-3): [cell 3](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-markov-chain-tutorial-3) [cell 4](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-markov-chain-tutorial-4) [cell 5](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-markov-chain-tutorial-5) [cell 6](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-markov-chain-tutorial-6) [cell 7](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-markov-chain-tutorial-7) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-markov-chain-tutorial-8) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-markov-chain-tutorial-9) [cell 10](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-markov-chain-tutorial-10) [cell 11](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-markov-chain-tutorial-11) [cell 12](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-markov-chain-tutorial-12) <!-- code-viz link -->

---

## Open Colab: A Bigram Markov Model of Language (Andrej Karpathy)

Lecture 2 of Andrej Karpathy's [*Neural Networks: Zero to Hero*](https://github.com/karpathy/nn-zero-to-hero) (MIT licensed, vendored in this repository at `files/nn-zero-to-hero`) is a Markov chain over characters, built twice.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part1_bigrams.ipynb)

[![The spelled-out intro to language modeling: building makemore (Andrej Karpathy)](https://img.youtube.com/vi/PaCmpygFfXo/0.jpg)](https://www.youtube.com/watch?v=PaCmpygFfXo)

*Video summary (text equivalent):* Karpathy trains a character-level model of names in two ways that turn out to be the same model. First he counts every character pair in the dataset into a 27×27 matrix and normalizes each row - this is a Markov chain transition matrix estimated by maximum likelihood, exactly the Markov chain from the main deck, just with letters instead of weather. He samples new names from it with a multinomial draw and scores the model by negative log likelihood. Then he rebuilds the identical distribution as a single-layer neural network trained by gradient descent, and shows the learned weights converge on the counts. The lesson for this module: an estimated transition matrix and a trained model are two routes to the same probability table, and NLL is how you tell whether either one fits.

---

## Open Colab: Beyond the Markov Assumption - WaveNet (Andrej Karpathy)

A bigram model conditions on one previous symbol; an HMM conditions on one hidden state. What if you need more context than that without the transition table exploding? Lecture 6 of *Neural Networks: Zero to Hero* answers with a hierarchy of dilated causal convolutions, and is useful background for the **Convolutional and Recurrent Neural Networks** assignment handed out with this module.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part5_cnn1.ipynb)

[![Building makemore Part 5: Building a WaveNet (Andrej Karpathy)](https://img.youtube.com/vi/t3YJ5hKiMQ0/0.jpg)](https://youtu.be/t3YJ5hKiMQ0)

*Video summary (text equivalent):* Karpathy widens the model's context window from a couple of characters to eight, and rather than flattening all eight into one wide layer he fuses them in pairs, then pairs of pairs - a tree-shaped stack of dilated causal convolutions in the style of DeepMind's WaveNet (2016). "Causal" is the key word for this module: each position may only look at earlier positions, the same one-directional constraint that makes forward-backward inference on an HMM well defined. Much of the video is spent on the unglamorous but essential skill of reading and debugging tensor shapes as they move through a deep stack.

---

## Open Colab: HMM - Viterbi/Forward-Backward (Core)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/HMM_Viterbi_Colab.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-viterbi-colab-5): [cell 5](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-viterbi-colab-5) [cell 6](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-viterbi-colab-6) [cell 7](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-viterbi-colab-7) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-viterbi-colab-8) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-viterbi-colab-9) [cell 11](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-viterbi-colab-11) [cell 12](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-viterbi-colab-12) [cell 13](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-viterbi-colab-13) <!-- code-viz link -->

---

## Open Colab: HMM - Robot Localization Heatmaps (Filtering)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/HMM_Robot_Localization_Heatmaps_From_Scratch.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-robot-localization-heatmaps-from-scratch-1): [cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-robot-localization-heatmaps-from-scratch-1) [cell 4](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-robot-localization-heatmaps-from-scratch-4) [cell 5](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-robot-localization-heatmaps-from-scratch-5) [cell 6](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-robot-localization-heatmaps-from-scratch-6) [cell 10](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-robot-localization-heatmaps-from-scratch-10) [cell 11](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-robot-localization-heatmaps-from-scratch-11) [cell 13](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-robot-localization-heatmaps-from-scratch-13) [cell 14](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-robot-localization-heatmaps-from-scratch-14) [cell 15](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-robot-localization-heatmaps-from-scratch-15) [cell 16](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-robot-localization-heatmaps-from-scratch-16) <!-- code-viz link -->

---

## Open Colab: HMM - Speech Commands (Tiny/Fast)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/HMM_Speech_Commands_Tiny_Fast.ipynb)

---

## Open Colab: HMM - Image Recognition (From Scratch)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/HMM_Image_Recognition_From_Scratch.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-image-recognition-from-scratch-1): [cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-image-recognition-from-scratch-1) [cell 3](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-image-recognition-from-scratch-3) [cell 4](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-image-recognition-from-scratch-4) [cell 5](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-image-recognition-from-scratch-5) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-image-recognition-from-scratch-8) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-image-recognition-from-scratch-9) [cell 10](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-image-recognition-from-scratch-10) [cell 11](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-image-recognition-from-scratch-11) [cell 12](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-image-recognition-from-scratch-12) <!-- code-viz link -->

---

## Open Colab: HMM - ECG Artifact Detector (From Scratch)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/HMM_ECG_Artifact_Detector_From_Scratch.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-ecg-artifact-detector-from-scratch-1): [cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-ecg-artifact-detector-from-scratch-1) [cell 2](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-ecg-artifact-detector-from-scratch-2) [cell 3](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-ecg-artifact-detector-from-scratch-3) [cell 5](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-ecg-artifact-detector-from-scratch-5) [cell 7](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-ecg-artifact-detector-from-scratch-7) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-ecg-artifact-detector-from-scratch-8) [cell 10](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-ecg-artifact-detector-from-scratch-10) [cell 11](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-ecg-artifact-detector-from-scratch-11) [cell 12](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-ecg-artifact-detector-from-scratch-12) [cell 13](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-ecg-artifact-detector-from-scratch-13) [cell 14](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-ecg-artifact-detector-from-scratch-14) <!-- code-viz link -->

---

## Open Colab: HMM - Bull/Bear Market Detection (From Scratch)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/HMM_Bull_Bear_Detection_From_Scratch.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-bull-bear-detection-from-scratch-1): [cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hmm-bull-bear-detection-from-scratch-1) <!-- code-viz link -->

---

## Open Colab: Multi‑Armed Bandits - Project Funding (From Scratch)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/ProjectFunding_MultiArmedBandit_FromScratch.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-projectfunding-multiarmedbandit-fromscratch-1): [cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-projectfunding-multiarmedbandit-fromscratch-1) [cell 3](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-projectfunding-multiarmedbandit-fromscratch-3) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-projectfunding-multiarmedbandit-fromscratch-9) [cell 10](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-projectfunding-multiarmedbandit-fromscratch-10) [cell 11](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-projectfunding-multiarmedbandit-fromscratch-11) [cell 12](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-projectfunding-multiarmedbandit-fromscratch-12) [cell 13](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-projectfunding-multiarmedbandit-fromscratch-13) [cell 14](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-projectfunding-multiarmedbandit-fromscratch-14) [cell 15](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-projectfunding-multiarmedbandit-fromscratch-15) [cell 16](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-projectfunding-multiarmedbandit-fromscratch-16) <!-- code-viz link -->

---

## Going Deeper: Why Value Iteration Converges

The Bellman operator $T[V](s) = \max_a \{ R(s,a) + \gamma \sum_{s'} P(s'\mid s,a) V(s') \}$ is a **$\gamma$‑contraction**:

$$
\lVert T[V]-T[W]\rVert_\infty \le \gamma \lVert V-W\rVert_\infty.
$$

So value iteration converges to $V^*$ from any starting $V_0$. A common stopping rule is $\lVert V_{k+1}-V_k \rVert_\infty \le \epsilon (1-\gamma)/(2\gamma)$. Each sweep costs $O(|\mathcal{S}|^2 |\mathcal{A}|)$ for a dense $P$.

**Discuss:** Why does a contraction guarantee that the starting guess does not matter?

<details><summary>Speaker notes</summary>

Every application of the operator shrinks the distance between any two guesses by a factor of gamma. So two different starting points get closer and closer, and both are pulled toward the one fixed point, V star. I would not ask you to prove it today. The idea to keep is that gamma less than 1 is what makes the iteration safe.

</details>

---

## Power Iteration on a Two-State Chain

Power iteration finds a steady state on a two-state chain:

```python
P = np.array([[0.9, 0.1],[0.3, 0.7]])
pi = np.array([0.5, 0.5])
for _ in range(20):
    pi = pi @ P
print("Approx stationary:", pi/pi.sum())
```

---

## Domain-Specific HMMs

### Robot Localization (Filtering)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/HMM_Robot_Localization_Heatmaps_From_Scratch.ipynb)

- Motion and observation models on grids; visualize belief $b_t(x)$.
- Effects of sensor noise vs. motion noise on convergence.

If observation reliability increases while motion is unchanged, the steady‑state belief tends to:

[(X)] Concentrate more sharply around the true state.
[( )] Spread out.
[( )] Remain unchanged.

### Speech Commands (Tiny/Fast)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/HMM_Speech_Commands_Tiny_Fast.ipynb)

- Discrete HMM over quantized audio features; Viterbi decoding for keywords.

### Image Recognition (From Scratch)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/HMM_Image_Recognition_From_Scratch.ipynb)

- HMMs for sequential pixel/patch models; emission design and scalability considerations.

### ECG Artifact Detector (From Scratch)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/HMM_ECG_Artifact_Detector_From_Scratch.ipynb)

- Binary latent state (“clean vs. artifact”); thresholding vs. HMM smoothing comparison.

### Bull/Bear Market Detection (From Scratch)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/HMM_Bull_Bear_Detection_From_Scratch.ipynb)

- Regime switching via HMM; state persistence and heavy‑tail emissions discussion.

---

---

## Project Funding Bandits - Colab Integration

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/ProjectFunding_MultiArmedBandit_FromScratch.ipynb)

- Compare $\varepsilon$‑greedy, UCB1, and Thompson.  
- Plot cumulative regret and arm‑pull counts; discuss exploration budgets.

UCB1 balances exploration and exploitation by:

[(X)] Adding a confidence bonus that shrinks with $N_a(t)$ and grows with $\ln t$.
[( )] Sampling from posterior Beta distributions.
[( )] Cycling arms uniformly.

---

## Exercises

1. **Value iteration** on a grid MDP with terminal rewards; compare synchronous vs. asynchronous sweeping.  
2. **HMM smoothing:** implement forward-backward and verify that smoothed marginals dominate filtered ones in information (entropy reduction).  
3. **Bandit comparison:** simulate Bernoulli arms with gaps $\Delta \in \{0.05,0.1,0.2\}$; compare regret of $\varepsilon$‑decreasing, UCB1, and Thompson.  
4. **POMDP bridge:** implement a tiny POMDP as an HMM with actions by augmenting the transition matrix per action and performing belief updates.

---

# Part II - In-Class Derivations

## Viterbi: The Question

Viterbi finds

$$
\arg\max_{q_1,\ldots,q_T} \Pr(q_1,\ldots,q_T,\ O_1,\ldots,O_T).
$$

Among all hidden stories that could have produced our clues, which single story is most plausible? We want the best overall path, not the best guess at each time step separately.

## Viterbi: Why Dynamic Programming

Trying every path means $N^T$ sequences for $N$ states and $T$ steps. That is exponential. Dynamic programming avoids this: at each time $t$, store the best way to have arrived at each state, and extend those step by step. The cost drops to $O(N^2 T)$.

## Viterbi: Two Tables

$$
\delta_t(j) = \max_{q_1,\dots,q_{t-1}}
\Pr(q_1,\dots,q_t=s_j,\ O_1,\dots,O_t)
$$

$\delta_t(j)$ is the score of the best story so far that ends in state $s_j$ at time $t$ and fits the first $t$ observations.

$$
\psi_t(j) = \arg\max_i \ \delta_{t-1}(i)\, a_{ij}
$$

$\psi_t(j)$ is the **backpointer**: if the best story ends in $s_j$, which state did it come from?

## Viterbi: Four Steps

- **Initialize:** $\delta_1(j) = \pi_j \, b_j(O_1)$
- **Recurse:** $\delta_t(j) = \Big( \max_i \delta_{t-1}(i)\, a_{ij} \Big) b_j(O_t)$
- **Terminate:** $q_T^* = \arg\max_j \delta_T(j)$
- **Backtrace:** $q_t^* = \psi_{t+1}(q_{t+1}^*)$ for $t=T-1,\dots,1$

At $t=1$ there is no past, so we use the start probability and the first emission. After that, each state picks its best predecessor and then multiplies by its emission.

## Umbrella World: The Model

Two states, Sunny (S) and Rainy (R). We observe Umbrella ($U$) or No Umbrella ($\bar U$).

- Start: $\pi_S = \pi_R = 0.5$
- Transitions: $a_{SS} = 0.7$, $a_{SR} = 0.3$, $a_{RS} = 0.4$, $a_{RR} = 0.6$
- Emissions: $b_S(U) = 0.1$, $b_S(\bar U) = 0.9$, $b_R(U) = 0.8$, $b_R(\bar U) = 0.2$

We see $O = (U,\ U,\ \bar U)$. What was the weather?

## Umbrella World: First Two Steps

**Step 1.** Observation $O_1 = U$:

$$
\delta_1(S) = 0.5 \cdot 0.1 = 0.05, \qquad \delta_1(R) = 0.5 \cdot 0.8 = 0.40
$$

**Step 2.** Observation $O_2 = U$:

$$
\delta_2(S) = \max\{0.05\cdot 0.7,\ 0.40\cdot 0.4\} \cdot 0.1 = 0.16 \cdot 0.1 = 0.016 \quad(\text{backpointer } R)
$$

$$
\delta_2(R) = \max\{0.05\cdot 0.3,\ 0.40\cdot 0.6\} \cdot 0.8 = 0.24 \cdot 0.8 = 0.192 \quad(\text{backpointer } R)
$$

## HMM Inference: Forward and Backward

Viterbi finds one best path. Two other questions come up. How likely is the whole observation sequence? What is the state at time $t$, given all the data?

**Forward** (filtering): $\alpha_t(k) = p(X_{1:t}, Z_t{=}k)$ with

$$
\alpha_{t+1}(j) = \Big[ \sum_i \alpha_t(i) A_{ij} \Big] \, b_j(X_{t+1}).
$$

**Backward:** $\beta_t(i) = p(X_{t+1:T} \mid Z_t{=}i)$ with

$$
\beta_t(i) = \sum_j A_{ij} \, b_j(X_{t+1}) \, \beta_{t+1}(j).
$$

**Smoothing:** $p(Z_t=k \mid X_{1:T}) \propto \alpha_t(k)\,\beta_t(k)$. Forward replaces Viterbi's max with a sum.

## Log Space and Learning

Long products of small probabilities underflow to zero. Work in **log space**, and replace the sum with `logsumexp`. To **learn** the parameters, Baum-Welch runs EM. The E-step computes $\gamma_t(k)=p(Z_t{=}k\mid X)$ and $\xi_t(i,j)$ with forward-backward. The M-step re-estimates

$$
\hat{\pi}_k = \gamma_1(k), \quad
\hat{A}_{ij} = \frac{\sum_{t=1}^{T-1} \xi_t(i,j)}{\sum_{t=1}^{T-1} \gamma_t(i)}.
$$

## Markov Decision Processes

An MDP adds **actions** and **rewards** to a Markov chain: $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ with discount $\gamma \in [0,1)$.

For a policy $\pi(a\mid s)$, the **value function** is

$$
V^{\pi}(s) = \mathbb{E}_{\pi} \Bigg[ \sum_{t=0}^{\infty} \gamma^t R(S_t, A_t) \;\Big|\; S_0=s \Bigg].
$$

The **Bellman optimality equation** is

$$
V^*(s) = \max_a \Big[ R(s,a) + \gamma \sum_{s'} P(s'\mid s,a) V^*(s') \Big].
$$

The optimal policy is **greedy** with respect to $V^*$.

## Value Iteration and Policy Iteration

**Value iteration** applies the Bellman update until the values settle:

$$
V_{k+1}(s) \leftarrow \max_a \Big[ R(s,a) + \gamma \sum_{s'} P(s'\mid s,a) V_k(s') \Big].
$$

**Policy iteration** alternates two steps: evaluate $V^{\pi}$ for the current policy, then improve $\pi \leftarrow \text{Greedy}(V^{\pi})$. It converges in finitely many steps for a finite MDP.

## Multi-Armed Bandits

$K$ arms have unknown reward distributions. At time $t$ you choose an arm $A_t$ and see a reward $R_t \sim \nu_{A_t}$. There is no state, only the **exploration-exploitation** trade-off.

**Cumulative regret** measures what you lost by not always pulling the best arm:

$$
\mathcal{R}_T = T \mu^* - \sum_{t=1}^T \mathbb{E}[R_t], \qquad \mu^* = \max_a \mu_a.
$$

## Three Strategies

- **$\varepsilon$‑greedy:** with probability $\varepsilon_t$ explore, otherwise pull the empirical best arm. A typical choice is $\varepsilon_t = c/t$.
- **UCB1:** pull $a_t = \arg\max_a \Big[ \hat{\mu}_a + \sqrt{\tfrac{2\ln t}{N_a(t)}} \Big]$. Its regret is $O(\sum_{a:\Delta_a>0} \tfrac{\ln T}{\Delta_a})$ with gaps $\Delta_a=\mu^*-\mu_a$.
- **Thompson sampling:** draw $\theta_a \sim \text{Beta}(\alpha_a,\beta_a)$ for each arm and pull the arm with the largest draw.

## Putting It Together

- An **HMM** is an MDP with hidden state and no actions. A **POMDP** adds actions and an observation model $O(o\mid s,a)$, and plans in **belief space** with $b'(s') = \eta \, O(o\mid s',a) \sum_s P(s'\mid s,a) b(s)$.
- Bandits minimize **regret**. MDPs maximize **discounted return**. In continuing tasks you may use **average reward** instead.

---

# Log Space and the Forward Recursion (moved from the class deck)

```python
def logsumexp(arr):
    m = np.max(arr)
    return m + np.log(np.sum(np.exp(arr - m)))

def forward_log(pi, A, logB):
    T = logB.shape[1]; K = A.shape[0]
    alpha = np.full((K, T), -np.inf)
    alpha[:,0] = np.log(pi) + logB[:,0]
    for t in range(1, T):
        for j in range(K):
            alpha[j,t] = logsumexp(alpha[:,t-1] + np.log(A[:,j])) + logB[j,t]
    return alpha

pi = np.array([0.6, 0.4]); A = np.array([[0.7,0.3],[0.2,0.8]])
# Emissions for a binary observation sequence, e.g., Bernoulli params per state
B = np.array([[0.9,0.1,0.9],[0.2,0.8,0.2]]); x = np.array([1,0,1])
logB = np.log(B*(x) + (1-B)*(1-x))
alpha = forward_log(pi, A, logB)
print("log p(x):", logsumexp(alpha[:,-1]))
```
