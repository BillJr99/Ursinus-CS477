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

[[MC]]
If observation reliability increases while motion is unchanged, the steady‑state belief tends to:
- (x) Concentrate more sharply around the true state.
- ( ) Spread out.
- ( ) Remain unchanged.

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

[[MC]]
UCB1 balances exploration and exploitation by:
- (x) Adding a confidence bonus that shrinks with $N_a(t)$ and grows with $\ln t$.
- ( ) Sampling from posterior Beta distributions.
- ( ) Cycling arms uniformly.

---

## Exercises

1. **Value iteration** on a grid MDP with terminal rewards; compare synchronous vs. asynchronous sweeping.  
2. **HMM smoothing:** implement forward-backward and verify that smoothed marginals dominate filtered ones in information (entropy reduction).  
3. **Bandit comparison:** simulate Bernoulli arms with gaps $\Delta \in \{0.05,0.1,0.2\}$; compare regret of $\varepsilon$‑decreasing, UCB1, and Thompson.  
4. **POMDP bridge:** implement a tiny POMDP as an HMM with actions by augmenting the transition matrix per action and performing belief updates.
