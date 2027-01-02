---
layout: assignment
permalink: Assignments/HMMModeling
title: "Assignment: Modeling Sequential Data with Hidden Markov Models"

info:
  points: 100
  goals:
    - Gain intuition for probabilistic modeling of sequences using Hidden Markov Models (HMMs).
    - Implement a toy-sized HMM from scratch for a real-world inspired sequential dataset.
    - Compare results with scikit-learn's hmmlearn implementation.
    - Interpret learned parameters (transition, emission, and initial probabilities).
  purpose: "You build a Hidden Markov Model by hand, check it against hmmlearn, and connect the math (transitions, emissions, likelihood, decoding) to real data."
  concepts:
    - Markov assumption and sequential dependencies
    - Hidden vs. observed variables
    - Forward-Backward algorithm and sequence likelihood
    - Viterbi decoding (most likely state path)
    - Baum-Welch parameter reestimation (EM algorithm)
    - Model selection and interpretation
    - Application of scikit-learn’s hmmlearn to a small dataset
  tasks:
    - Implement a simple HMM class with forward, backward, and Viterbi algorithms.
    - Generate synthetic sequences and visualize state emissions.
    - Apply scikit-learn’s hmmlearn to a small real dataset (e.g., UCI weather or POS tagging subset).
    - Compare parameters learned by EM with your manual estimates.
    - Discuss interpretability and potential biases.
  first_draft:
    description: "A short first draft, scored 1 to 3 in each category. Submit it by its due date and use the feedback in your final draft."
    rubric:
      - description: "Synthetic HMM and forward algorithm"
        one: "The simulation or forward algorithm does not run yet."
        two: "The simulation runs, but the forward algorithm is missing or wrong."
        three: "The simulation and the forward algorithm run on the umbrella example."
      - description: "Viterbi or hmmlearn started"
        one: "Neither is started."
        two: "One of them is started and does not finish."
        three: "Viterbi runs on the synthetic data, or hmmlearn fits a first model."
      - description: "Questions for feedback"
        one: "No questions or notes."
        two: "A question or blocker is described, but not what you tried."
        three: "Specific questions about what is hard, with what you already tried."
      - description: "Submitted on time"
        one: "Submitted two or more days late, or not at all."
        two: "Submitted up to one day late."
        three: "Submitted on or before the due date and time."
      - description: "Documentation"
        one: "No comments or notes on what runs."
        two: "Some comments or notes, but a reader cannot tell how to run the draft."
        three: "Comments on the main steps and a short note saying what works, what does not, and how to run it."
      - description: "Files and organization"
        one: "Draft files are missing, scattered, or mixed with junk (checkpoints, caches, old copies)."
        two: "The draft files are there but loose, out of order, or with a few stray files."
        three: "One tidy submission with only the draft files, in the same order as the assignment's stages."
      - description: "Naming"
        one: "Draft files have default names (Untitled.ipynb, IMG_0042.jpg), and the file or function names the assignment specifies are not used."
        two: "Draft names are mostly clear, but the names the assignment specifies are not followed everywhere, or the naming style changes from file to file."
        three: "The names the assignment specifies are followed, and any other names are clear and use one convention throughout."
  rubric:
    - weight: 7
      description: "Stage 1: transition, emission and initial probabilities, 100 simulated days and hidden versus observed plot"
      preemerging: "The hidden versus observed plot for 100 simulated days is missing, or has no axis labels or legend."
      beginning: "The plot is labeled, but it does not show both the Sunny and Rainy states and the umbrella observations."
      progressing: "The plot is labeled and shows the states and the observations, with one unclear part."
      proficient: "The plot is labeled, shows the Sunny and Rainy states and the umbrella observations, and your discussion refers to it."
    - weight: 8
      description: "Stage 2: forward algorithm implementation"
      preemerging: "The forward algorithm is incomplete or does not run."
      beginning: "It runs, but the normalized last alpha row does not sum to 1 or the sequence likelihood is wrong, or the answer is hardcoded."
      progressing: "It runs, the normalized last alpha row sums to 1 and the likelihood is right, with one small defect or missing check."
      proficient: "It runs, the normalized last alpha row sums to 1, the sequence likelihood is right, and your submission shows the check."
    - weight: 8
      description: "Stage 3: Viterbi decoding compared with the true state path"
      preemerging: "The Viterbi decoder is incomplete or does not run."
      beginning: "It runs, but its path is not compared with the true simulated path, or the agreement is not reported, or the answer is hardcoded."
      progressing: "It runs and its path is compared with the true path with the agreement reported, with one small defect or missing check."
      proficient: "It runs, its path is compared with the true simulated path, the agreement is reported, and your submission shows how you verified it."
    - weight: 7
      description: "Stage 4: hmmlearn on a real dataset with a state overlay plot"
      preemerging: "The real sequence with the hmmlearn state overlay is missing, or has no axis labels or legend."
      beginning: "The plot is labeled, but the dataset source or the number of states is not stated."
      progressing: "The plot is labeled, and the dataset source and number of states are stated, with one unclear part."
      proficient: "The plot is labeled, the dataset source and number of states are stated, and your discussion refers to the plot."
    - weight: 4
      description: "Stage 4: interpretation of learned transition and emission matrices"
      preemerging: "A sentence or two on the transition and emission matrices, with no evidence from your results."
      beginning: "The discussion describes the matrices but ties no plot, table or number from your run to them."
      progressing: "The discussion cites numbers or plots from your run and explains what the matrices mean."
      proficient: "The discussion cites numbers or plots, explains what the matrices mean, and says what you would change or test next."
    - weight: 7
      description: "Stage 5: the five discussion questions"
      preemerging: "Answers are missing, or they do not address the questions."
      beginning: "Each answer is a sentence with no reason."
      progressing: "Each answer is correct and gives a reason from the course material or your results."
      proficient: "Each answer is correct and gives a reason with an example or number from your own work."
    - weight: 7
      description: "Stage 6: creative option data, HMM design and state semantics"
      preemerging: "The data and HMM design (states, emissions) for your option are only partly given, with no meaning for each state."
      beginning: "The data and design are given, but the meaning of each state is unclear or wrong."
      progressing: "The data and design are given with the meaning of each state, with one small gap."
      proficient: "The data and design are given with the meaning of each state, and you say why you chose them."
    - weight: 5
      description: "Stage 6: model selection across at least two values of K"
      preemerging: "A sentence or two on comparing K values, with no evidence from your results."
      beginning: "At least two K values are compared, but not by average per-sequence log-likelihood, or interpretability is not discussed."
      progressing: "At least two K values are compared by average per-sequence log-likelihood and interpretability, with numbers, and you choose one."
      proficient: "At least two K values are compared by average per-sequence log-likelihood and interpretability, you choose one with a reason, and say what you would test next."
    - weight: 6
      description: "Stage 6: Viterbi on three examples, noise robustness, and library versus scratch"
      preemerging: "A sentence or two on the decoded examples, noise check and library comparison, with no evidence from your results."
      beginning: "One or two of the three parts (three decoded examples, noise check, library versus scratch) are missing, or they have no plots or numbers."
      progressing: "All three parts are shown with plots or numbers, with one gap in the discussion."
      proficient: "All three parts are shown with plots or numbers, and the discussion explains the changes in state assignments and why EM may reach different local optima."
    - weight: 8
      description: "Technical completeness and insight (the add-on)"
      preemerging: "Data handling, training, decoding and metrics are mostly missing or wrong, and the discussion does not say what the states mean or how well the model fits."
      beginning: "Data handling, training, decoding and metrics are present but have errors or gaps, and the discussion names states and K without justifying them."
      progressing: "Data handling, training, decoding and metrics are correct with one small gap, and the discussion gives clear state meanings and a reasoned K."
      proficient: "Data handling, training, decoding and metrics are correct and complete, and the discussion gives clear state meanings, a thoughtful K, and an honest account of how well the model fits the data."
    - weight: 5
      description: "Submitted on time"
      preemerging: "Not submitted before it closes, 10 days after the due date."
      beginning: "Submitted two or more days late, before it closes. The 10% per day late penalty also applies."
      progressing: "Submitted up to one day late. The 10% late penalty also applies."
      proficient: "Submitted on or before the due date and time."
    - weight: 3
      description: "Submission logistics"
      preemerging: "Submitted in the wrong place or format, or split across several submissions, so the grader has to ask for it."
      beginning: "Submitted in the right place, but with the wrong file type, more than one submission, or links that do not open."
      progressing: "Submitted once in the right place with the right file types, with one broken link or stray file."
      proficient: "One ZIP on Canvas, correct file types, and every link opens."
    - weight: 3
      description: "Documented"
      preemerging: "Almost no comments or notes, and a reader cannot tell how to run your work."
      beginning: "Some comments or notes, but a reader cannot tell what each stage does or how to run it."
      progressing: "Each function has a docstring or comment, each stage has a markdown note, and seeds, hyperparameters and library versions are listed, with one gap."
      proficient: "Each function has a docstring or comment, each stage has a markdown note, seeds, hyperparameters and library versions are listed, and a reader can run it from your notes alone."
    - weight: 3
      description: "All required files included"
      preemerging: "More than half of the items in What to Turn In are missing."
      beginning: "One or two required items are missing, empty, or will not open."
      progressing: "Every required item is present and opens, but one is incomplete."
      proficient: "Every item in What to Turn In is present, opens, and is complete: the notebook or scripts (custom and hmmlearn HMMs), the plots (hidden versus observed, state overlay), and the concise report that answers the discussion questions."
    - weight: 3
      description: "Nothing extraneous"
      preemerging: "The submission includes build output, a virtual environment, large data files, a secret, or several old copies."
      beginning: "The submission includes several stray items (.DS_Store, __pycache__, .ipynb_checkpoints, duplicate or old versions)."
      progressing: "One or two stray files that do not affect the work."
      proficient: "Only the required items: no checkpoints, caches, virtual environments, data dumps, old copies or secrets."
    - weight: 3
      description: "Well organized"
      preemerging: "The notebook or files are in no clear order, or cells fail when run top to bottom."
      beginning: "Some structure, but the order is hard to follow or the layout changes from section to section."
      progressing: "A clear structure with one inconsistency."
      proficient: "The notebook follows the stage order with a heading per stage, runs top to bottom without edits, and formatting is consistent."
    - weight: 3
      description: "Properly named"
      preemerging: "Files and code have default or unclear names (Untitled.ipynb, final2.py, x1), and the names the assignment gives are not used."
      beginning: "Some names are clear or follow the assignment, but others are generic, or the naming style is inconsistent."
      progressing: "The names the assignment gives are used (A or transmat, B or emission, pi, alpha, forward, viterbi), and other names are clear and consistent, with one exception."
      proficient: "The names the assignment gives are used (A or transmat, B or emission, pi, alpha, forward, viterbi), and other names are clear and use one convention throughout."
    - weight: 10
      description: "Use of first draft feedback"
      preemerging: "No sign that the first-draft feedback was read, and the revision does not mention it."
      beginning: "The feedback is mentioned, but the revision changes little."
      progressing: "The revision changes things in response to the feedback, and a short note says what changed and why."
      proficient: "The revision responds to the feedback throughout, and a short reflection says what changed, what did not, and why."
tags:
  - ai
  - probabilistic-models
---

## What to Do

A Hidden Markov Model (HMM) explains a sequence of observations through hidden states that follow a Markov chain. You build one from scratch on a toy weather example, check your code against `hmmlearn`, apply it to real data, then design your own HMM problem. The [Hidden Markov Models tutorial]({{ site.baseurl }}/Tutorials/HiddenMarkovModels) works the Viterbi recursion and forward-backward by hand before you code them.

### Stage 0: Set up

```python
import numpy as np
import matplotlib.pyplot as plt
from hmmlearn import hmm
from sklearn.preprocessing import LabelEncoder
np.random.seed(42)
```

### Stage 1: A toy HMM

Two hidden states, **Sunny** and **Rainy**, drive what you can see: whether someone carries an umbrella (1) or not (0). Weather changes daily by a Markov chain, and each observation depends only on that day's state.

1. Define the transition matrix `A`, emission matrix `B` and initial probabilities `pi`.

```python
states = ['Sunny', 'Rainy']
obs = ['NoUmbrella', 'Umbrella']

# Hidden state transition probabilities
A = np.array([[0.8, 0.2],   # Sunny → Sunny/Rainy
              [0.4, 0.6]])  # Rainy → Sunny/Rainy

# Emission probabilities P(obs | state)
B = np.array([[0.9, 0.1],   # Sunny → NoUmbrella/Umbrella
              [0.3, 0.7]])  # Rainy → NoUmbrella/Umbrella

# Initial state probabilities
pi = np.array([0.6, 0.4])
```

{:start="2"}
2. Simulate 100 days, and plot the hidden and observed sequences.

```python
def sample_hmm(A, B, pi, n_steps):
    n_states = A.shape[0]
    n_obs = B.shape[1]
    states = np.zeros(n_steps, dtype=int)
    obs = np.zeros(n_steps, dtype=int)
    states[0] = np.random.choice(n_states, p=pi)
    obs[0] = np.random.choice(n_obs, p=B[states[0]])
    for t in range(1, n_steps):
        states[t] = np.random.choice(n_states, p=A[states[t-1]])
        obs[t] = np.random.choice(n_obs, p=B[states[t]])
    return states, obs

states_seq, obs_seq = sample_hmm(A, B, pi, 100)

plt.figure(figsize=(10,3))
plt.plot(states_seq, 'o-', label="Hidden state (0=Sunny,1=Rainy)")
plt.plot(obs_seq + 0.1, 'x-', label="Observation (0=NoUmbrella,1=Umbrella)")
plt.legend(); plt.show()
```

### Stage 2: The forward algorithm

The forward algorithm gives the likelihood of an observation sequence $$O$$ under the model $$\lambda$$:

$$
P(O | \lambda) = \sum_i \alpha_T(i), \qquad
\alpha_t(j) = \left( \sum_i \alpha_{t-1}(i) a_{ij} \right) b_j(O_t),
$$

where $$\alpha_t(i) = P(O_1, \dots, O_t, X_t = i \mid \lambda)$$. Run it on your simulated sequence.

```python
def forward_algorithm(A, B, pi, O):
    N = A.shape[0]  # number of states
    T = len(O)
    alpha = np.zeros((T, N))
    alpha[0] = pi * B[:, O[0]]
    for t in range(1, T):
        for j in range(N):
            alpha[t, j] = B[j, O[t]] * np.sum(alpha[t-1] * A[:, j])
    return alpha, np.sum(alpha[-1])
```

**Checkpoint:** Normalize the last row of `alpha`. Does it sum to 1?

### Stage 3: Viterbi decoding

Viterbi finds the most likely hidden state sequence for the observations. Run it on your simulated data.

```python
def viterbi_decode(A, B, pi, O):
    N, T = A.shape[0], len(O)
    delta = np.zeros((T, N))
    psi = np.zeros((T, N), dtype=int)
    delta[0] = np.log(pi * B[:, O[0]])
    for t in range(1, T):
        for j in range(N):
            seq_probs = delta[t-1] + np.log(A[:, j])
            psi[t, j] = np.argmax(seq_probs)
            delta[t, j] = np.max(seq_probs) + np.log(B[j, O[t]])
    states = np.zeros(T, dtype=int)
    states[-1] = np.argmax(delta[-1])
    for t in reversed(range(1, T)):
        states[t-1] = psi[t, states[t]]
    return states
```

**Checkpoint:** How closely does the Viterbi path match the true simulated path? Report the agreement.

### Stage 4: `hmmlearn` on real data

Fit a model from `hmmlearn` to a sequence. The starter below generates a small synthetic temperature
series, so it runs anywhere and has no license restriction; swap in a licensed real dataset (for example
a UCI weather series) if you prefer, and name whatever source you use.

```python
import numpy as np

# Synthetic daily temperature series generated for this assignment.
# Source: numpy default_rng(477); no external data, no license restriction.
rng = np.random.default_rng(477)
n_days = 240
regime = np.zeros(n_days, dtype=int)
for t in range(1, n_days):
    regime[t] = regime[t-1] + rng.choice([-1, 0, 1], p=[0.15, 0.7, 0.15])
    regime[t] = int(np.clip(regime[t], 0, 2))
temps = np.array([12.0, 19.0, 27.0])[regime] + rng.normal(0.0, 1.5, n_days)

obs_disc = np.digitize(temps, bins=np.percentile(temps, [33, 66])).reshape(-1, 1)

model = hmm.CategoricalHMM(n_components=3, n_iter=50, random_state=42)
model.fit(obs_disc)
hidden_states = model.predict(obs_disc)

plt.figure(figsize=(10, 3))
plt.plot(temps[:200], label="Temperature")
plt.plot(hidden_states[:200], label="HMM states")
plt.legend(); plt.show()
```

**Checkpoint:** State your dataset source and the number of states. What does the transition matrix say about daily regime shifts? What do the emission probabilities mean (low, mid and high temperature)?

### Stage 5: Discuss

Answer these in your report:

1. Compare your hand-built HMM and `hmmlearn`. How do the transition and emission probabilities differ?
2. How does the number of hidden states change interpretability and likelihood?
3. How does Viterbi decoding relate to Bayesian inference and MAP estimation?
4. If your data had missing or noisy observations, how could the HMM handle them?
5. How do HMMs differ, in concept and in practice, from feedforward networks for sequences?

### Stage 6: Your own HMM problem

Choose one option, or propose your own. Implement it end to end. Use your Stage 2 and 3 routines where they fit, then check against `hmmlearn`. You need:

1. A clear modeling goal.
2. The HMM design: states, emissions and priors.
3. Training and decoding.
4. An evaluation with an interpretation.

**Option A: digit stroke patterns.** Scan each 8 by 8 image from `sklearn.datasets.load_digits` row by row as a length 8 sequence. Each observation is a row's intensity. Hidden states capture regimes such as blank, light stroke and heavy stroke.

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from hmmlearn import hmm

digits = load_digits()
X_imgs = digits.images        # shape: (n_samples, 8, 8)
y_lbls = digits.target

def row_series(img):
    # length-8 sequence: mean intensity per row (normalize to [0,1])
    v = img.mean(axis=1)
    v = (v - v.min()) / (np.ptp(v) + 1e-8)
    return v

seqs = [row_series(img) for img in X_imgs]

# Build an HMM dataset for Gaussian emissions:
# Each sequence must be shape (T, 1) and lengths array tells hmmlearn the boundaries.
X_concat = np.concatenate([s.reshape(-1,1) for s in seqs], axis=0)
lengths = [len(s) for s in seqs]

# Choose K hidden states to reflect stroke regimes (try K ∈ {2,3,4}).
K = 3
model = hmm.GaussianHMM(n_components=K, covariance_type="diag", n_iter=200, random_state=0)
model.fit(X_concat, lengths)

# Decode (Viterbi) on a few sequences and visualize
def plot_decode(idx):
    s = seqs[idx].reshape(-1,1)
    z = model.predict(s)
    plt.figure(figsize=(6,2))
    plt.plot(s[:,0], marker="o", label="row intensity")
    plt.step(range(len(z)), z, where="mid", label="states (Viterbi)")
    plt.title(f"Digit={y_lbls[idx]}  (K={K})")
    plt.legend(); plt.tight_layout(); plt.show()

for idx in [0, 1, 2]:
    plot_decode(idx)
```

1. What meaning do you give each state?
2. Compare $$K=2$$ and $$K=4$$. Which gives the more interpretable segmentation?
3. Compute the average per-time-step log-likelihood by digit class. Does the HMM capture class-specific structure?

**Option B: character stream.** Treat text as the observations. Hidden states stand for latent writing modes, such as vowel-heavy and consonant-heavy. Use a two-state HMM with categorical emissions $$X_t \mid Z_t=k \sim \mathrm{Cat}(\boldsymbol{\phi}_k)$$ over an alphabet $$\mathcal{V}$$, trained with Baum-Welch (EM). You may compare with your own forward-backward and M-step updates.

```python
import numpy as np
from hmmlearn import hmm

text = ("in data we trust but we also verify "
        "models are wrong some are useful "
        "probabilistic thinking helps us reason under uncertainty")
alphabet = sorted({c for c in text if c.isalpha() or c == " "})
char2i = {c:i for i,c in enumerate(alphabet)}
seq = np.array([char2i[c] for c in text], dtype=int).reshape(-1, 1)

K = 2  # latent modes
model = hmm.CategoricalHMM(n_components=K, n_iter=200, random_state=0)
model.n_features = len(alphabet)
model.fit(seq)

z = model.predict(seq)  # Viterbi path
# Inspect emissions
phi = model.emissionprob_  # shape (K, |V|)
for k in range(K):
    top = np.argsort(-phi[k])[:8]
    print(f"State {k}: ", [(alphabet[j], round(phi[k,j],3)) for j in top][:8])
```

1. Do the two states separate vowels and spaces from consonants, or something else?
2. If you remove spaces or lowercase the vowels, how does $$\boldsymbol{\phi}_k$$ change?
3. Try $$K=3$$. What does each state's character distribution show?

**Option C: your own.** Pick a small sequence task you care about, for example gesture phases from synthetic accelerometer data, or toy market regimes from generated returns. Give the data (generated, or its source), the HMM design, the training and decoding, and an evaluation with a meaningful metric such as segmentation purity or predictive log-likelihood.

**Evaluate your option:**

1. **Model selection.** Compare at least two values of $$K$$. Choose $$K^*$$ by average per-sequence log-likelihood and interpretability.
2. **Decoding.** Show Viterbi sequences for at least three examples.
3. **Robustness.** Add a little observation noise, rerun, and describe how the state assignments change.
4. **Library versus scratch.** Where you can, repeat training or decoding with your own routines and compare with `hmmlearn`. EM may land on different local optima.

### First draft

Submit a first draft by its due date, and use the feedback in your final draft. The draft needs the simulation and the forward algorithm running on the umbrella example, Viterbi or `hmmlearn` started, and your questions.

## What to Turn In

Submit one ZIP per student on Canvas with:

1. A notebook or `.py` scripts with both your own and the `hmmlearn` HMMs.
2. Plots of the hidden versus observed sequences (synthetic example), and a real dataset sequence with the HMM state overlay.
3. A concise report that answers the discussion questions and interprets the learned parameters.
4. Optional: one modification, such as Gaussian emissions or training on several sequences.

Name files so they say whose work they are and which assignment, using the same convention as your other course files. Keep the names `A` or `transmat`, `B` or `emission`, `pi`, `alpha`, `forward` and `viterbi` where the code above uses them. Leave out downloaded datasets, model checkpoints, virtual environments, `__pycache__`, `.ipynb_checkpoints`, and OS and IDE files (`.DS_Store`, `.idea`, `.vscode`). If you submit a Git repository, add a `.gitignore` for them.

## How It Is Graded

The rubric has a row for each stage and for the Stage 6 evaluation, a row for technical completeness and insight, then rows for on time, logistics, documentation, files, organization, naming and use of first-draft feedback. Discussion rows ask you to cite a plot or number from your own run.

## Self-Check

- [ ] The last `alpha` row, normalized, sums to 1.
- [ ] You report how closely Viterbi matches the true path.
- [ ] You state the real dataset's source and number of states.
- [ ] Your Stage 6 work compares at least two values of $$K$$, shows three decoded examples, and checks noise.
- [ ] The notebook runs top to bottom, and the ZIP holds only the required items.
