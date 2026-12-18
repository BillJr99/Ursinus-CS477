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

Each of the three models answers a different question. A Markov chain asks where the system goes next. A hidden Markov model asks what is really going on behind what we can see. A bandit asks which option to try when we do not know the payoffs. The same idea sits under all three: the next step depends on a small, well-defined piece of the past. Keep that in mind and the rest is bookkeeping.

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

Run this first. Later cells use `np` without importing it again, so if one of them fails with a NameError, this is the cell you skipped.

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

This is a real assumption, not a fact of nature. Real weather remembers more than yesterday. We accept the simplification because it makes the math tractable, and it is often close enough. For the Do, check that students read a row for today and a column for tomorrow, and not the other way around. For the Discuss, ask where the missing probability would have gone, and what tomorrow would look like in that case.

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

Have students answer the Discuss by looking at what the rows and columns of $P$ mean. Listen for answers that talk about convention only, and ask what each entry of the new vector adds up. Mention that a matrix with columns as today would multiply on the other side, so both conventions are the same idea. For the Do, watch for arithmetic slips and point out that the sum check catches most of them.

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

Take a show of hands on both answers, then ask for a reason from each side. Ask what "long run" would mean for a chain that never mixes. Next slide we find the steady state two ways, by brute force and by eigenvectors.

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

Collect predictions before anyone runs the cell. After the run, compare the two printed lines and ask how many digits agree. For the changed start, ask students to say what they expected and what they saw, and tie it to the previous slide. Ask why the eigenvector line divides by its sum.

</details>

## PageRank: A Random Surfer

PageRank estimates how important a web page is. Picture a surfer who:

- starts on a random page,
- clicks a random link on each page, and
- sometimes gets bored and jumps to a random page.

Pages the surfer visits more often in the long run rank higher. That is a Markov chain: pages are states, links are transition probabilities, and boredom is the **damping factor** $d \approx 0.85$.

**Discuss:** What goes wrong if a page has no outgoing links?

<details><summary>Speaker notes</summary>

Have students try the surfer on a small graph with one dead-end page. Ask what each row of the matrix would look like for that page. Listen for students who say the page is just unimportant, and ask what happens to the surfer's long-run share. The random jump is the fix, and we see exactly how on the next slides.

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

This matrix is just the link graph written as probabilities. Row A says: from A, half the time go to B and half to C. The sanity check, rows summing to 1, is the same one we used for the weather.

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

Ask students to connect this to the definition of a regular chain from the Steady State slide. Have them check one entry of $P$ by hand, such as the one for A to B. Point out that this is the theory from earlier paying off.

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

Collect written rankings before anyone runs the code. Have students follow the links on the slide to justify their ranking, then compare with the printed ranks. Ask why two pages might end up close and what B's links contribute. For the Do, ask what the damping factor controls and why the ranks move when it changes.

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

Take answers from the room and ask students to justify which is hidden and which is observed. Then ask what we actually want to know and why we cannot see it. Connect to the table of parts. Read the product formula aloud as a story: the start, times each transition, times each emission.

</details>

## Viterbi: The Question

Viterbi finds

$$
\arg\max_{q_1,\ldots,q_T} \Pr(q_1,\ldots,q_T,\ O_1,\ldots,O_T).
$$

Among all hidden stories that could have produced our clues, which single story is most plausible? We want the best overall path, not the best guess at each time step separately.

**Discuss:** Why might picking the best state at each time step separately give a bad path?

<details><summary>Speaker notes</summary>

Ask students to invent a small case on paper with two time steps and a very unlikely transition. Listen for answers that ignore the transitions, and ask what the score would be missing. Connect the answer to why the path must be scored as a whole.

</details>

## Viterbi: Why Dynamic Programming

Trying every path means $N^T$ sequences for $N$ states and $T$ steps. That is exponential.

Dynamic programming avoids this. Do not re-solve the same subproblem. Instead, at each time $t$, store the best way to have arrived at each state, and extend those step by step. The cost drops to $O(N^2 T)$.

**Discuss:** With 3 states and 20 time steps, how many paths would brute force check?

<details><summary>Speaker notes</summary>

Have students use the counting formula from the slide and compare answers. Watch for people who multiply instead of raise to a power. After the brute-force count, ask them to apply the cost formula for dynamic programming and compare the two. Close with why this algorithm exists.

</details>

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

**Do:** Say in your own words what $\delta_2(\text{Rainy})$ means.

<details><summary>Speaker notes</summary>

Have students answer in their own words before you read anything. Listen for answers that confuse "most likely state at time 2" with "best story ending in that state." Offer the scoreboard picture for delta and the breadcrumb trail for psi. Stress that we never need the full list of paths, only these two tables.

</details>

## Viterbi: Four Steps

- **Initialize:** $\delta_1(j) = \pi_j \, b_j(O_1)$
- **Recurse:** $\delta_t(j) = \Big( \max_i \delta_{t-1}(i)\, a_{ij} \Big) b_j(O_t)$
- **Terminate:** $q_T^* = \arg\max_j \delta_T(j)$
- **Backtrace:** $q_t^* = \psi_{t+1}(q_{t+1}^*)$ for $t=T-1,\dots,1$

At $t=1$ there is no past, so we use the start probability and the first emission. After that, each state picks its best predecessor and then multiplies by its emission.

**Discuss:** Which step uses the transition probabilities $a_{ij}$?

<details><summary>Speaker notes</summary>

Ask students to read the four lines silently and point to the symbols that matter. Take answers and ask each person to say what the other three steps use instead. The goal is that every student can say what each line does in a sentence.

</details>

## Umbrella World: The Model

Two states, Sunny (S) and Rainy (R). We observe Umbrella ($U$) or No Umbrella ($\bar U$).

- Start: $\pi_S = \pi_R = 0.5$
- Transitions: $a_{SS} = 0.7$, $a_{SR} = 0.3$, $a_{RS} = 0.4$, $a_{RR} = 0.6$
- Emissions: $b_S(U) = 0.1$, $b_S(\bar U) = 0.9$, $b_R(U) = 0.8$, $b_R(\bar U) = 0.2$

We see $O = (U,\ U,\ \bar U)$. What was the weather?

**Discuss:** Before computing anything, guess the weather on each day.

<details><summary>Speaker notes</summary>

Get a guess on the board first, because the numbers should match intuition. Have students look at the emission probabilities and say how much each observation should move their guess. Ask them to say what they would do about the third day. Then see what Viterbi says, and compare it with the guesses.

</details>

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

**Do:** Compute $\delta_3(S)$ and $\delta_3(R)$ for $O_3 = \bar U$. Then trace back the full path.

<details><summary>Speaker notes</summary>

Give teams several minutes. Have them build a small table of delta and backpointers for each day. Watch for forgetting the emission factor, and for taking the max over the wrong index. When they trace back, ask them to write the path one letter per day. Ask which story is ahead after the second umbrella and by roughly how much. Check that the code on the next slide agrees.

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

For the Discuss, have students mark each of the four steps on the code with a pen. For the Do, collect written predictions before running. After the run, check that the output agrees with the hand calculation. Remind them that state index 0 is Sunny and 1 is Rainy. In real code with long sequences, these products underflow, so we work in log space, which is next.

</details>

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

**Smoothing:** $p(Z_t=k \mid X_{1:T}) \propto \alpha_t(k)\,\beta_t(k)$.

**Discuss:** Forward replaces Viterbi's max with a sum. What question does each answer?

<details><summary>Speaker notes</summary>

Ask students to compare the Forward and Viterbi recursions line by line and name the one operation that differs. Have them state the question each answers in a sentence. Then ask when you would use filtering and when smoothing, and what each is allowed to see.

</details>

## Log Space and Learning

Long products of small probabilities underflow to zero. Work in **log space**, and replace the sum with `logsumexp`:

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

To **learn** the parameters, Baum-Welch runs EM. The E-step computes $\gamma_t(k)=p(Z_t{=}k\mid X)$ and $\xi_t(i,j)$ with forward-backward. The M-step re-estimates

$$
\hat{\pi}_k = \gamma_1(k), \quad
\hat{A}_{ij} = \frac{\sum_{t=1}^{T-1} \xi_t(i,j)}{\sum_{t=1}^{T-1} \gamma_t(i)}.
$$

**Do:** Run the cell. Why do we subtract `m` before taking `exp`?

<details><summary>Speaker notes</summary>

Have students try `np.exp(1000)` and `np.exp(-1000)` in a scratch cell and see what comes out. Then ask them to explain the subtraction in their own words, and why the answer does not change. Baum-Welch is only a sketch today. The idea is to guess the hidden states softly using the current model, then re-estimate the model from those guesses, and repeat.

</details>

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

**Discuss:** What does a small $\gamma$ say about how the agent values the future?

<details><summary>Speaker notes</summary>

Ask students to compute the worth of a reward ten steps away for two different values of gamma and compare. Listen for "discounting" used without meaning. Then walk through the Bellman equation in words: the best immediate reward plus the discounted value of where you land. It defines V star in terms of itself, which is why we solve it by iteration.

</details>

## Value Iteration and Policy Iteration

**Value iteration** applies the Bellman update until the values settle:

$$
V_{k+1}(s) \leftarrow \max_a \Big[ R(s,a) + \gamma \sum_{s'} P(s'\mid s,a) V_k(s') \Big].
$$

**Policy iteration** alternates two steps: evaluate $V^{\pi}$ for the current policy, then improve $\pi \leftarrow \text{Greedy}(V^{\pi})$. It converges in finitely many steps for a finite MDP.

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

Collect written predictions for all four states before anyone runs the cell. Have students use the transition table to trace which state leads where under each action. After the run, compare predictions with the printed values and ask about any that differ. Ask what the pattern of values says about distance from the reward and the role of gamma.

</details>

## Multi‑Armed Bandits

$K$ arms have unknown reward distributions. At time $t$ you choose an arm $A_t$ and see a reward $R_t \sim \nu_{A_t}$. There is no state, only the **exploration-exploitation** trade-off.

**Cumulative regret** measures what you lost by not always pulling the best arm:

$$
\mathcal{R}_T = T \mu^* - \sum_{t=1}^T \mathbb{E}[R_t], \qquad \mu^* = \max_a \mu_a.
$$

**Discuss:** You have a favorite restaurant and a new one just opened. When do you try it?

<details><summary>Speaker notes</summary>

Take a few real answers from the room and ask what each person's rule would be. Name the two failure modes by asking what happens if you always go to the favorite and what happens if you always try something new. Then tie regret to the formula on the slide: it counts what you lost compared with always picking the best.

</details>

## Three Strategies

- **$\varepsilon$‑greedy:** with probability $\varepsilon_t$ explore, otherwise pull the empirical best arm. A typical choice is $\varepsilon_t = c/t$.
- **UCB1:** pull $a_t = \arg\max_a \Big[ \hat{\mu}_a + \sqrt{\tfrac{2\ln t}{N_a(t)}} \Big]$. Its regret is $O(\sum_{a:\Delta_a>0} \tfrac{\ln T}{\Delta_a})$ with gaps $\Delta_a=\mu^*-\mu_a$.
- **Thompson sampling:** draw $\theta_a \sim \text{Beta}(\alpha_a,\beta_a)$ for each arm and pull the arm with the largest draw.

**Discuss:** In UCB1, what happens to the bonus for an arm we have pulled many times?

<details><summary>Speaker notes</summary>

Have students find the pull count in the formula and say what happens to the bonus as it grows. Ask what that does to an arm that has rarely been pulled. Name the principle as optimism in the face of uncertainty. Then ask how Thompson sampling could get a similar effect from randomness alone.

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

Collect predictions for both questions before anyone runs the code. After the first run, compare the printed means with the true ones and ask about any arm that was pulled more or less than expected. For the second run, have students describe what changed and why, in terms of the gaps between arms. Connect to the gap in the regret bound.

</details>

## Putting It Together

- An **HMM** is an MDP with hidden state and no actions. A **POMDP** adds actions and an observation model $O(o\mid s,a)$, and plans in **belief space** with $b'(s') = \eta \, O(o\mid s',a) \sum_s P(s'\mid s,a) b(s)$.
- Bandits minimize **regret**. MDPs maximize **discounted return**. In continuing tasks you may use **average reward** instead.

**Discuss:** Is a bandit an MDP? What is its state?

**Do:** Open the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-mdphmmbandits-practice.md). Run at least one HMM notebook and the bandit notebook, then try the exercises.

<details><summary>Speaker notes</summary>

Ask students to compare the bandit setup with the MDP definition and say which parts are missing. Take two or three answers before moving on. Then review how the three models nest, from simplest to most general. Next, we will use these ideas in reinforcement learning. The practice deck has the notebooks and exercises, and students should attempt them before the assignment.

</details>

## Further Reading

These are optional. Use them after class if you want more depth.

- [Karpathy, Zero to Hero, Lecture 2: Building makemore, a Bigram Character-Level Model (Video)](https://www.youtube.com/watch?v=PaCmpygFfXo)
- [Karpathy, Zero to Hero, Lecture 2 Notebook: Bigram Counts, Maximum Likelihood, and Sampling](https://ipynb.js.org/?url=https%3A%2F%2Fraw.githubusercontent.com%2Fkarpathy%2Fnn-zero-to-hero%2Frefs%2Fheads%2Fmaster%2Flectures%2Fmakemore%2Fmakemore_part1_bigrams.ipynb)
- [Karpathy, Zero to Hero, Lecture 6 Notebook: Dilated Causal Convolutions](https://ipynb.js.org/?url=https%3A%2F%2Fraw.githubusercontent.com%2Fkarpathy%2Fnn-zero-to-hero%2Frefs%2Fheads%2Fmaster%2Flectures%2Fmakemore%2Fmakemore_part5_cnn1.ipynb)
