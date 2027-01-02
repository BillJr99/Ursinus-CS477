<!--
author:   William M. Mongan
language: en
narrator: US English Male

comment: Render with https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-mdphmmbandits.md

import: https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md

link:   https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-4
        https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap
-->

# Markov Decision Processes, Hidden Markov Models, and Multi‑Armed Bandits

Three models, one theme: making good decisions when the world is uncertain. We start with the simplest one, the Markov chain, and add one idea at a time.

**By the end of today you can:**

- Step a Markov chain forward and find its steady state
- Explain how PageRank turns links into a Markov chain
- Decode the most likely hidden states of an HMM with Viterbi
- Write the Bellman equation and run value iteration
- Compare epsilon-greedy, UCB1 and Thompson sampling on a bandit

After class, the Colab notebooks, quizzes and exercises are in the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-mdphmmbandits-practice.md).

<details><summary>Speaker notes</summary>

A Markov chain asks where the system goes next, an HMM asks what is really going on behind what we see, and a bandit asks which option to try. The same idea sits under all three: the next step depends on a small, well-defined piece of the past.

</details>

## How Today Runs

| Part | What your team does |
|---|---|
| Markov chains and PageRank | Step a chain and say what the stationary state means |
| HMMs and Viterbi | Decode one hidden path by hand |
| MDPs and value iteration | Read a Bellman backup and say what it improves |
| Bandits | Compare three strategies on a toy reward table |

**Do:** Move to your team and rotate roles (Manager, Recorder, Presenter, Reflector). The Recorder keeps the team's list of what each model assumes about the past.

<details><summary>Speaker notes</summary>

The plan is the shape of the meeting, not a minute-by-minute script. Let a team that is productive stay on a part a little longer.

</details>

## Setup

<!-- run: id=cs477-liascript-mdphmmbandits-1 viz=env -->
```python
import numpy as np
np.set_printoptions(precision=4, suppress=True)
print("Utilities ready.")
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-mdphmmbandits-1) <!-- code-viz link -->

**Do:** Run the cell. Every later code cell assumes it has run.

<details><summary>Speaker notes</summary>

Run this first. Later cells use `np` without importing it again, so a NameError means this cell was skipped.

</details>

## The Markov Property

> **The future depends only on the present, not the past.**

Let's model the weather with three states: `Sunny`, `Cloudy` and `Rainy`. Each row of the **transition matrix** is today, and each column is tomorrow.

$$
P = \begin{bmatrix}
0.6 & 0.3 & 0.1 \\\\
0.4 & 0.4 & 0.2 \\\\
0.2 & 0.6 & 0.2
\end{bmatrix}
$$

**Discuss:** Why must every row sum to 1? What would a row that sums to 0.9 mean?

**Do:** If today is Sunny, what is the chance that tomorrow is Rainy? Read it from the matrix.

<details><summary>Speaker notes</summary>

This is a real assumption, not a fact of nature. For the Do, check they read a row for today and a column for tomorrow. For the Discuss, ask where the missing probability went.

</details>

## Stepping Forward by Hand

Today is Sunny, so $\mathbf{x}_0 = [1, 0, 0]$. Tomorrow is $\mathbf{x}_1 = \mathbf{x}_0 P = [0.6,\ 0.3,\ 0.1]$.

The day after is $\mathbf{x}_2 = \mathbf{x}_1 P$. Each entry is a weighted sum:

- Sunny: $0.6(0.6)+0.3(0.4)+0.1(0.2)=0.36+0.12+0.02=0.50$
- Cloudy: $0.6(0.3)+0.3(0.4)+0.1(0.6)=0.18+0.12+0.06=0.36$
- Rainy: $0.6(0.1)+0.3(0.2)+0.1(0.2)=0.06+0.06+0.02=0.14$

So $\mathbf{x}_2 = [0.50,\ 0.36,\ 0.14]$.

**Discuss:** Why do we multiply the vector on the left, $\mathbf{x}P$, and not on the right?

**Do:** Compute $\mathbf{x}_3$ with your team. Check that it sums to 1.

<details><summary>Speaker notes</summary>

Have students answer from the rows and columns of $P$. For the Do, watch for arithmetic slips; the sum check catches most of them.

</details>

## Steady State

A chain is **regular** if some power of $P$ has all positive entries. A regular chain has one **steady-state distribution** $\pi$ with

$$
\pi P = \pi, \qquad \pi_1 + \pi_2 + \pi_3 = 1.
$$

Equivalently, $\pi$ is the eigenvector of $P^T$ with eigenvalue 1.

For a general chain with states $\{1,\dots,S\}$, $P_{ij}=p(X_{t+1}{=}j \mid X_t{=}i)$ and the $t$‑step matrix is $P^t$. **Mixing** and **ergodicity** control how fast the chain reaches $\pi$.

**Discuss:** If you start in a different state, does the long-run answer change?

<details><summary>Speaker notes</summary>

Take a show of hands on both answers, then ask for a reason. Ask what "long run" means for a chain that never mixes.

</details>

## Finding the Steady State in Code

<!-- run: id=cs477-liascript-mdphmmbandits-2 viz=env -->
```python
import numpy as np

P = np.array([
    [0.6, 0.3, 0.1],
    [0.4, 0.4, 0.2],
    [0.2, 0.6, 0.2]
])

x0 = np.array([1,0,0])

# evolve for 10 steps
x = x0
for _ in range(10):
    x = x @ P

print("After 10 days:", x)

# steady state via eigenvector method
vals, vecs = np.linalg.eig(P.T)
idx = np.argmin(np.abs(vals - 1))
pi = vecs[:, idx].real
pi = pi / pi.sum()
print("Steady state:", pi)
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-mdphmmbandits-2) <!-- code-viz link -->

**Discuss:** Predict whether "After 10 days" and "Steady state" will match.

**Do:** Run the cell. Change the starting vector to `[0, 0, 1]` and rerun.

<details><summary>Speaker notes</summary>

Collect predictions before anyone runs the cell. Afterward ask why the eigenvector line divides by its sum.

</details>

## PageRank: A Random Surfer

PageRank estimates how important a web page is. Picture a surfer who:

- starts on a random page,
- clicks a random link on each page, and
- sometimes gets bored and jumps to a random page.

Pages the surfer visits more often in the long run rank higher. That is a Markov chain: pages are states, links are transition probabilities, and boredom is the **damping factor** $d \approx 0.85$.

**Discuss:** What goes wrong if a page has no outgoing links?

<details><summary>Speaker notes</summary>

Have students try the surfer on a small graph with one dead-end page. The random jump is the fix.

</details>

## PageRank: The Link Matrix

Three pages: **A** links to B and C, **B** links to C, and **C** links to A. If a page has several links, we split probability equally.

Rows are "from" and columns are "to":

$$
A =
\begin{bmatrix}
0 & \tfrac{1}{2} & \tfrac{1}{2} \\
0 & 0 & 1 \\
1 & 0 & 0
\end{bmatrix}
$$

**Do:** Check that each row sums to 1. Then draw the three pages and their links.

<details><summary>Speaker notes</summary>

This matrix is the link graph written as probabilities. Rows sum to 1, the same check as the weather.

</details>

## PageRank: Adding Teleportation

With probability $1-d$ the surfer jumps to any page. The Google matrix is

$$
P = dA + (1-d)\frac{1}{n}\mathbf{1}\mathbf{1}^T, \quad d=0.85,\ n=3
$$

Teleportation adds $\frac{1-d}{3} = 0.05$ to every entry:

$$
P =
\begin{bmatrix}
0.05 & 0.475 & 0.475 \\
0.05 & 0.05  & 0.90 \\
0.90 & 0.05  & 0.05
\end{bmatrix}
$$

Teleportation makes the chain **irreducible** and **aperiodic**, so it has a unique steady state $\pi = \pi P$. That steady state is the PageRank.

**Discuss:** Why does every entry need to be positive for the steady state to be unique?

<details><summary>Speaker notes</summary>

Ask students to connect this to the regular-chain definition. Have them check one entry of $P$ by hand.

</details>

## PageRank in Code

Start with an equal guess, $x^{(0)} = (\tfrac13,\tfrac13,\tfrac13)$, and repeat $x^{(k+1)} = x^{(k)} P$ until it stops changing. This is **power iteration**.

<!-- run: id=cs477-liascript-mdphmmbandits-3 viz=env -->
```python
import numpy as np

# Transition matrix from the example
A = np.array([
    [0,   1/2, 1/2],
    [0,   0,   1  ],
    [1,   0,   0  ]
])

def pagerank(A, d=0.85, tol=1e-8, max_iter=100):
    n = A.shape[0]
    teleport = np.ones((n, n)) / n
    P = d * A + (1 - d) * teleport

    x = np.ones(n) / n  # start uniformly
    for _ in range(max_iter):
        x_new = x @ P
        if np.linalg.norm(x_new - x, 1) < tol:
            return x_new
        x = x_new
    return x

print("PageRank:", pagerank(A))
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-mdphmmbandits-3) <!-- code-viz link -->

**Discuss:** Which page do you expect to rank highest? Why might A and C be close?

**Do:** Run it, then change `d` to 0.5 and watch the ranks move toward equal.

<details><summary>Speaker notes</summary>

Collect written rankings before anyone runs the code. Ask what the damping factor controls and why the ranks move.

</details>

## Hidden Markov Models: What Is Hidden?

In an HMM the system moves through **hidden states** we cannot see. Each state emits an **observation** we can see. The hidden states follow a Markov chain.

| Part | Symbol | Meaning |
|---|---|---|
| Hidden states | $S = \{s_1, \dots, s_N\}$ | what is really going on |
| Observations | $O = (o_1, \dots, o_T)$ | what we can see |
| Transitions | $a_{ij} = P(q_{t+1}=s_j \mid q_t=s_i)$ | how states change |
| Emissions | $b_j(k) = P(\text{obs}=v_k \mid q_t=s_j)$ | what each state shows |
| Start | $\pi_i = P(q_1 = s_i)$ | where we begin |

The joint probability factors as

$$
p(Z_{1:T}, X_{1:T}) = p(Z_1) \prod_{t=1}^{T-1} p(Z_{t+1}\mid Z_t) \prod_{t=1}^{T} p(X_t\mid Z_t).
$$

**Discuss:** You see a friend carrying an umbrella. What is hidden, and what do you observe?

<details><summary>Speaker notes</summary>

Ask which is hidden and which is observed, and why we cannot see it. Read the product formula aloud as a story.

</details>

## Viterbi: The Question

Viterbi finds the single most plausible hidden path, not the best guess at each step separately. The objective is in the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-mdphmmbandits-practice.md).

**Discuss:** Why might picking the best state at each time step separately give a bad path?

<details><summary>Speaker notes</summary>

Ask students to invent a small case with a very unlikely transition, and what the score would be missing.

</details>

## Viterbi: Why Dynamic Programming

Brute force checks $N^T$ paths. Dynamic programming stores the best way to reach each state at each time, which drops the cost to $O(N^2 T)$. The counting is in the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-mdphmmbandits-practice.md).

**Discuss:** With 3 states and 20 time steps, how many paths would brute force check?

<details><summary>Speaker notes</summary>

Have students use the counting formula and compare. Watch for multiplying instead of raising to a power.

</details>

## Viterbi: Two Tables

The two tables are $\delta_t(j)$, the score of the best story ending in state $s_j$ at time $t$, and $\psi_t(j)$, its backpointer. Both formulas are in the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-mdphmmbandits-practice.md).

**Do:** Say in your own words what $\delta_2(\text{Rainy})$ means.

<details><summary>Speaker notes</summary>

Have students answer in their own words. The scoreboard is delta, the breadcrumb trail is psi.

</details>

## Viterbi: Four Steps

- **Initialize:** $\delta_1(j) = \pi_j \, b_j(O_1)$
- **Recurse:** $\delta_t(j) = \Big( \max_i \delta_{t-1}(i)\, a_{ij} \Big) b_j(O_t)$
- **Terminate:** $q_T^* = \arg\max_j \delta_T(j)$
- **Backtrace:** $q_t^* = \psi_{t+1}(q_{t+1}^*)$ for $t=T-1,\dots,1$

At $t=1$ we use the start probability and the first emission; after that, each state picks its best predecessor and multiplies by its emission.

**Discuss:** Which step uses the transition probabilities $a_{ij}$?

<details><summary>Speaker notes</summary>

Ask students to read the four lines and point to the symbols that matter.

</details>

## Umbrella World: The Model

Two states, Sunny (S) and Rainy (R); observations Umbrella ($U$) or No Umbrella ($\bar U$).

- Start: $\pi_S = \pi_R = 0.5$
- Transitions: $a_{SS} = 0.7$, $a_{SR} = 0.3$, $a_{RS} = 0.4$, $a_{RR} = 0.6$
- Emissions: $b_S(U) = 0.1$, $b_S(\bar U) = 0.9$, $b_R(U) = 0.8$, $b_R(\bar U) = 0.2$

We see $O = (U,\ U,\ \bar U)$.

**Discuss:** Before computing anything, guess the weather on each day.

<details><summary>Speaker notes</summary>

Get a guess on the board first. Have students say how much each observation should move it.

</details>

## Umbrella World: First Two Steps

The first two delta values, with their backpointers, are in the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-mdphmmbandits-practice.md).

**Do:** Compute $\delta_3(S)$ and $\delta_3(R)$ for $O_3 = \bar U$. Then trace back the full path.

<details><summary>Speaker notes</summary>

Have teams build a table of delta and backpointers. Watch for forgetting the emission factor.

</details>

## Viterbi in Python

```python
import numpy as np

# Transition probabilities
A = np.array([[0.7, 0.3],
              [0.4, 0.6]])

# Emission probabilities
B = np.array([[0.1, 0.9],   # Sunny emits (Umbrella, NoUmbrella)
              [0.8, 0.2]])  # Rainy emits (Umbrella, NoUmbrella)

# Initial distribution
pi = np.array([0.5, 0.5])

obs_map = {"Umbrella": 0, "NoUmbrella": 1}
O = ["Umbrella", "Umbrella", "NoUmbrella"]
Oidx = [obs_map[o] for o in O]
```

```python
def viterbi(A, B, pi, O):
    T = len(O)
    N = A.shape[0]

    delta = np.zeros((T, N))
    psi = np.zeros((T, N), dtype=int)

    # Initialization
    delta[0] = pi * B[:, O[0]]

    # Dynamic programming recursion
    for t in range(1, T):
        for j in range(N):
            probs = delta[t-1] * A[:, j]
            psi[t, j] = np.argmax(probs)
            delta[t, j] = probs[psi[t, j]] * B[j, O[t]]

    # Backtrace
    path = np.zeros(T, dtype=int)
    path[-1] = np.argmax(delta[-1])
    for t in range(T-2, -1, -1):
        path[t] = psi[t+1, path[t+1]]

    return path, delta

path, delta = viterbi(A, B, pi, Oidx)
print("Most likely state sequence indices:", path)
```

**Discuss:** Find the line of code for each of the four Viterbi steps.

**Do:** Change the observations to all `"NoUmbrella"` and predict the path before you run it.

<details><summary>Speaker notes</summary>

Have students mark the four steps on the code. Remind them index 0 is Sunny and 1 is Rainy.

</details>

## HMM Inference: Forward and Backward

Viterbi finds one best path. Forward filtering gives $p(X_{1:t}, Z_t{=}k)$, backward gives $p(X_{t+1:T} \mid Z_t{=}i)$, and smoothing combines them as $p(Z_t=k \mid X_{1:T}) \propto \alpha_t(k)\,\beta_t(k)$. The recursions are in the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-mdphmmbandits-practice.md).

```python
def logsumexp(arr):
    m = np.max(arr)
    return m + np.log(np.sum(np.exp(arr - m)))
```

The full `forward_log` recursion and a worked run are in the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-mdphmmbandits-practice.md).

**Discuss:** Forward replaces Viterbi's max with a sum. What question does each answer?

<details><summary>Speaker notes</summary>

Ask students to compare Forward and Viterbi line by line and name the one operation that differs.

</details>

## Log Space and Learning

Long products of small probabilities underflow; work in **log space** with `logsumexp`. Baum-Welch learns the parameters with EM, and the update formulas are in the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-mdphmmbandits-practice.md).



**Do:** Run the cell. Why do we subtract `m` before taking `exp`?

<details><summary>Speaker notes</summary>

Have students try `np.exp(1000)` and `np.exp(-1000)`, then explain the subtraction in their own words.

</details>

## Markov Decision Processes

An MDP adds **actions** and **rewards** to a Markov chain: $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ with discount $\gamma$. The value function and the Bellman optimality equation are in the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-mdphmmbandits-practice.md). The optimal policy is **greedy** with respect to $V^*$.

**Discuss:** What does a small $\gamma$ say about how the agent values the future?

<details><summary>Speaker notes</summary>

Ask students to compute a reward ten steps away for two values of gamma. Walk through the Bellman equation in words.

</details>

## Value Iteration and Policy Iteration

**Value iteration** applies the Bellman update until the values settle; **policy iteration** alternates evaluating $V^{\pi}$ and improving $\pi \leftarrow \text{Greedy}(V^{\pi})$. The update rule is in the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-mdphmmbandits-practice.md).

```python
S, A = 4, [0,1]  # toy; two actions
P = {
    (0,0): [(1,1.0)], (0,1): [(0,1.0)],
    (1,0): [(2,1.0)], (1,1): [(1,1.0)],
    (2,0): [(3,1.0)], (2,1): [(2,1.0)],
    (3,0): [(3,1.0)], (3,1): [(3,1.0)],
}
R = {(s,a): (1.0 if s==2 and a==0 else 0.0) for s in range(S) for a in A}
gamma = 0.95
V = np.zeros(S)
for _ in range(100):
    V_new = np.zeros_like(V)
    for s in range(S):
        Qs = []
        for a in A:
            Qs.append(R[(s,a)] + gamma*sum(p*V[s2] for s2,p in [(s2,prob) for (s2,prob) in P[(s,a)]]))
        V_new[s] = max(Qs)
    if np.max(np.abs(V_new - V)) < 1e-6: break
    V = V_new
print("V* ~", V)
```

**Discuss:** Only state 2, action 0 pays a reward. Predict $V^*$ for each of the four states.

**Do:** Run it and compare with your prediction.

<details><summary>Speaker notes</summary>

Collect written predictions for all four states. Ask what the pattern says about distance from the reward.

</details>

## Multi‑Armed Bandits

$K$ arms have unknown reward distributions; there is no state, only the **exploration-exploitation** trade-off. **Cumulative regret** measures what you lost by not always pulling the best arm. The regret formula is in the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-mdphmmbandits-practice.md).

**Discuss:** You have a favorite restaurant and a new one just opened. When do you try it?

<details><summary>Speaker notes</summary>

Take a few real answers and name the two failure modes. Tie regret to the formula in the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-mdphmmbandits-practice.md).

</details>

## Three Strategies

- **$\varepsilon$‑greedy:** with probability $\varepsilon_t$ explore, otherwise pull the empirical best arm. A typical choice is $\varepsilon_t = c/t$.
- **UCB1:** pull $a_t = \arg\max_a \Big[ \hat{\mu}_a + \sqrt{\tfrac{2\ln t}{N_a(t)}} \Big]$. Its regret is $O(\sum_{a:\Delta_a>0} \tfrac{\ln T}{\Delta_a})$ with gaps $\Delta_a=\mu^*-\mu_a$.
- **Thompson sampling:** draw $\theta_a \sim \text{Beta}(\alpha_a,\beta_a)$ for each arm and pull the arm with the largest draw.

**Discuss:** In UCB1, what happens to the bonus for an arm we have pulled many times?

<details><summary>Speaker notes</summary>

Have students find the pull count and say what happens to the bonus as it grows.

</details>

## UCB1 in Code

```python
rng = np.random.default_rng(0)
mus = np.array([0.2, 0.5, 0.6])
K = len(mus); T = 500
success = np.zeros(K); pulls = np.zeros(K)
est = np.zeros(K); reward_sum = 0.0
# pull each arm once
for a in range(K):
    r = (rng.random() < mus[a]).astype(float); reward_sum += r
    success[a] += r; pulls[a] += 1; est[a] = success[a]/pulls[a]
for t in range(K+1, T+1):
    ucb = est + np.sqrt(2*np.log(t)/pulls)
    a = int(np.argmax(ucb))
    r = (rng.random() < mus[a]).astype(float)
    reward_sum += r
    success[a] += r; pulls[a] += 1; est[a] = success[a]/pulls[a]
regret = T*mus.max() - reward_sum
print("Estimated means:", est, "Regret:", round(regret,2))
```

**Discuss:** Which arm should get the most pulls? Which should get the fewest?

**Do:** Run it. Then change `mus` to `[0.5, 0.55, 0.6]` and compare the estimated means with the true ones.

<details><summary>Speaker notes</summary>

Collect predictions before running. For the second run, ask what changed in terms of the gaps between arms.

</details>

## Putting It Together

- An **HMM** is an MDP with hidden state and no actions. A **POMDP** adds actions and an observation model $O(o\mid s,a)$, and plans in **belief space** with $b'(s') = \eta \, O(o\mid s',a) \sum_s P(s'\mid s,a) b(s)$.
- Bandits minimize **regret**. MDPs maximize **discounted return**. In continuing tasks you may use **average reward** instead.

**Discuss:** Is a bandit an MDP? What is its state?

**Do:** Open the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-mdphmmbandits-practice.md). Run at least one HMM notebook and the bandit notebook, then try the exercises.

**You've succeeded when** you can say whether the model you ran is hidden, sequential, or a bandit.

<details><summary>Speaker notes</summary>

Ask which parts of the MDP definition a bandit is missing. Review how the three models nest, simplest to most general.

</details>

## Further Reading

These are optional. Use them after class if you want more depth.

- [Karpathy, Zero to Hero, Lecture 2: Building makemore, a Bigram Character-Level Model (Video)](https://www.youtube.com/watch?v=PaCmpygFfXo)
- [Karpathy, Zero to Hero, Lecture 2 Notebook: Bigram Counts, Maximum Likelihood, and Sampling](https://ipynb.js.org/?url=https%3A%2F%2Fraw.githubusercontent.com%2Fkarpathy%2Fnn-zero-to-hero%2Frefs%2Fheads%2Fmaster%2Flectures%2Fmakemore%2Fmakemore_part1_bigrams.ipynb)
- [Karpathy, Zero to Hero, Lecture 6 Notebook: Dilated Causal Convolutions](https://ipynb.js.org/?url=https%3A%2F%2Fraw.githubusercontent.com%2Fkarpathy%2Fnn-zero-to-hero%2Frefs%2Fheads%2Fmaster%2Flectures%2Fmakemore%2Fmakemore_part5_cnn1.ipynb)

## Reflection

Take five minutes and write one sentence for each of these.

- **Personal.** What idea from today changed how you think about a ranking or recommendation you see every day?
- **Technical.** What is one question you still have about inference and exploration?
- **Societal.** Who benefits and who is affected by an automated ranking or allocation?

**Do:** Post your three sentences in the team chat before you leave.

<details><summary>Speaker notes</summary>

Collect the personal line informally. The point is that the technical work connects to a system they already use and to a decision that lands on someone else.

</details>
