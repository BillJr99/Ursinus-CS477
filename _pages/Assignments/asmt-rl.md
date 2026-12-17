---
layout: assignment
permalink: Assignments/ReinforcementLearning
title: "Assignment: Reinforcement Learning — From Scratch, with Libraries, and a Creative Challenge"

info:
  points: 100
  goals:
    - Derive and implement core RL algorithms from first principles.
    - Implement tabular Value Iteration and Q-Learning from scratch on toy MDPs.
    - Use a library environment (e.g., Gymnasium) with a baseline RL agent.
    - Analyze exploration, convergence, and policy quality with clear metrics.
    - Complete a scaffolded creative RL mini-project.
  purpose: "This assignment develops practical proficiency with Reinforcement Learning, connecting Bellman equations to working agents. You will code tabular algorithms, then use libraries for scaled tasks, and finally solve a small creative problem."
  concepts:
    - Markov Decision Processes (MDPs), policies, returns
    - Bellman expectation/optimality equations and contraction
    - Value Iteration and Q-Learning
    - Exploration strategies (\(\epsilon\)-greedy, softmax), learning rates
    - Evaluation: returns, sample efficiency, state visitation
  tasks:
    - Implement Value Iteration and Q-Learning from scratch on a gridworld.
    - Train an agent with a library environment (Gymnasium) and compare results.
    - Complete a creative mini-project with instrumentation and analysis.
  first_draft:
    description: "A short first draft, scored 1 to 3 in each category. Submit it by its due date and use the feedback in your final draft."
    rubric:
      - description: "Stage 1 value iteration"
        one: "The gridworld or value iteration does not run yet."
        two: "The gridworld is defined, but value iteration does not converge."
        three: "The gridworld and value iteration run and the values or policy are shown."
      - description: "Q-learning started"
        one: "No Q-learning code yet."
        two: "The Q-learning update is written, but it does not run on the grid."
        three: "Q-learning runs on the gridworld and a first return curve is shown."
      - description: "Questions for feedback"
        one: "No questions or notes."
        two: "A question or blocker is described, but not what you tried."
        three: "Specific questions about what is hard, with what you already tried."
      - description: "Submitted on time"
        one: "Submitted more than 2 days after the first-draft due date, or not at all."
        two: "Submitted 1 to 2 days after the first-draft due date."
        three: "Submitted by the first-draft due date."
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
    - weight: 5
      description: "Stage 1.1: 4x4 gridworld definition"
      preemerging: "Your submission gives the gridworld (states, actions, terminals, step cost and transitions) only in part, and it is missing a plot or printout of the grid."
      beginning: "Your submission gives the gridworld (states, actions, terminals, step cost and transitions), but it is unclear or incorrect on a plot or printout of the grid."
      progressing: "Your submission gives the gridworld (states, actions, terminals, step cost and transitions) with a plot or printout of the grid, with one small gap."
      proficient: "Your submission gives the gridworld (states, actions, terminals, step cost and transitions) with a plot or printout of the grid, and you say why you chose it."
    - weight: 10
      description: "Stage 1.2: value iteration, convergence check and policy arrows"
      preemerging: "Your figure for the value iteration convergence (max change per sweep) and the policy arrows is missing, or has no axis labels or legend."
      beginning: "Your figure for the value iteration convergence (max change per sweep) and the policy arrows is labeled but does not show a falling delta and arrows that point toward the terminal rewards."
      progressing: "Your figure for the value iteration convergence (max change per sweep) and the policy arrows is labeled and shows a falling delta and arrows that point toward the terminal rewards, with one unclear part."
      proficient: "Your figure for the value iteration convergence (max change per sweep) and the policy arrows is labeled, shows a falling delta and arrows that point toward the terminal rewards, and your written discussion refers to it."
    - weight: 10
      description: "Stage 2: tabular Q-learning with epsilon-greedy exploration and comparison with value iteration"
      preemerging: "Your code for the Q-learning loop is incomplete or does not run."
      beginning: "Your code for the Q-learning loop runs but gives wrong results when checked against the optimal policy from value iteration, with the number of episodes needed for near-optimal returns reported, or you hardcoded the answer."
      progressing: "Your code for the Q-learning loop runs and gives correct results when checked against the optimal policy from value iteration, with the number of episodes needed for near-optimal returns reported, with one small defect or missing check."
      proficient: "Your code for the Q-learning loop runs and gives correct results when checked against the optimal policy from value iteration, with the number of episodes needed for near-optimal returns reported, and your submission shows how you verified it."
    - weight: 8
      description: "Stage 3: FrozenLake-v1 (or a stated local substitute) with moving-average return and tuning"
      preemerging: "Your figure for the moving-average return curve is missing, or has no axis labels or legend."
      beginning: "Your figure for the moving-average return curve is labeled but does not show the effect of the exploration and learning rates you adjusted."
      progressing: "Your figure for the moving-average return curve is labeled and shows the effect of the exploration and learning rates you adjusted, with one unclear part."
      proficient: "Your figure for the moving-average return curve is labeled, shows the effect of the exploration and learning rates you adjusted, and your written discussion refers to it."
    - weight: 7
      description: "Stage 4.1 and 4.2: warehouse environment and Q-learning scaffold completed"
      preemerging: "Your code for the warehouse grid with moving hazards, pickup and drop-off rewards, and the Q-learning agent is incomplete or does not run."
      beginning: "Your code for the warehouse grid with moving hazards, pickup and drop-off rewards, and the Q-learning agent runs but gives wrong results when checked against a trained agent that completes a delivery, or you hardcoded the answer."
      progressing: "Your code for the warehouse grid with moving hazards, pickup and drop-off rewards, and the Q-learning agent runs and gives correct results when checked against a trained agent that completes a delivery, with one small defect or missing check."
      proficient: "Your code for the warehouse grid with moving hazards, pickup and drop-off rewards, and the Q-learning agent runs and gives correct results when checked against a trained agent that completes a delivery, and your submission shows how you verified it."
    - weight: 6
      description: "Stage 4.3: reward shaping and hazards without reward hacking"
      preemerging: "Your discussion of your discussion of the reward and hazard changes (what you changed, the sample efficiency effect, and why it is not reward hacking) is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the reward and hazard changes (what you changed, the sample efficiency effect, and why it is not reward hacking) describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the reward and hazard changes (what you changed, the sample efficiency effect, and why it is not reward hacking) cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the reward and hazard changes (what you changed, the sample efficiency effect, and why it is not reward hacking) cites specific results, explains the cause, and says what you would change or test next."
    - weight: 7
      description: "Stage 4.3: epsilon-greedy versus softmax exploration with visitation heatmaps"
      preemerging: "Your figure for the state visitation heatmaps for both exploration methods is missing, or has no axis labels or legend."
      beginning: "Your figure for the state visitation heatmaps for both exploration methods is labeled but does not show a comparison of how each explores."
      progressing: "Your figure for the state visitation heatmaps for both exploration methods is labeled and shows a comparison of how each explores, with one unclear part."
      proficient: "Your figure for the state visitation heatmaps for both exploration methods is labeled, shows a comparison of how each explores, and your written discussion refers to it."
    - weight: 7
      description: "Stage 4.3: ablation over alpha, gamma and hazard dynamics"
      preemerging: "Your discussion of your discussion of the ablation (several values of alpha, gamma and the hazard dynamics, with the effect on convergence and final policy quality) is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the ablation (several values of alpha, gamma and the hazard dynamics, with the effect on convergence and final policy quality) describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the ablation (several values of alpha, gamma and the hazard dynamics, with the effect on convergence and final policy quality) cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the ablation (several values of alpha, gamma and the hazard dynamics, with the effect on convergence and final policy quality) cites specific results, explains the cause, and says what you would change or test next."
    - weight: 4
      description: "Stage 4.3: greedy policy visualization for carrying and not carrying"
      preemerging: "Your figure for the rendered greedy policy over the grid for the carrying and not-carrying cases is missing, or has no axis labels or legend."
      beginning: "Your figure for the rendered greedy policy over the grid for the carrying and not-carrying cases is labeled but does not show an arrow in every cell."
      progressing: "Your figure for the rendered greedy policy over the grid for the carrying and not-carrying cases is labeled and shows an arrow in every cell, with one unclear part."
      proficient: "Your figure for the rendered greedy policy over the grid for the carrying and not-carrying cases is labeled, shows an arrow in every cell, and your written discussion refers to it."
    - weight: 4
      description: "Short analysis (2 to 3 pages) of the creative project with ablations"
      preemerging: "Your discussion of your discussion of the written analysis of the creative project is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the written analysis of the creative project describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the written analysis of the creative project cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the written analysis of the creative project cites specific results, explains the cause, and says what you would change or test next."
    - weight: 3
      description: "Submitted on time"
      preemerging: "Submitted 6 to 10 days after the due date."
      beginning: "Submitted 3 to 5 days after the due date."
      progressing: "Submitted 1 to 2 days after the due date."
      proficient: "Submitted by the due date. (The 10% per day late penalty and the 10 day closing date in the syllabus are applied separately.)"
    - weight: 3
      description: "Submission logistics"
      preemerging: "Submitted in the wrong place or format, or split across several submissions, so the grader has to ask for it."
      beginning: "Submitted in the right place, but with the wrong file type, more than one submission, or links that do not open."
      progressing: "Submitted once in the right place with the right file types, with one broken link or stray file."
      proficient: "One submission, in the course submission system (Canvas) as the page lists, correct file types, and every link opens."
    - weight: 4
      description: "Documentation"
      preemerging: "Almost no comments or notes, and a reader cannot tell how to run your work."
      beginning: "Some comments or notes, but a reader cannot tell what each stage does or how to run it."
      progressing: "Code has docstrings or comments on each function, markdown notes explain each stage, and seeds, hyperparameters and library versions are listed, with one gap."
      proficient: "Code has docstrings or comments on each function, markdown notes explain each stage, and seeds, hyperparameters and library versions are listed, and a reader can run it from the instructions alone."
    - weight: 3
      description: "All required files included"
      preemerging: "More than half of the items in What to Turn In are missing."
      beginning: "One or two required items are missing, empty, or will not open."
      progressing: "Every required item is present and opens, but one is incomplete."
      proficient: "Every item in What to Turn In is present, opens, and is complete: the notebook or scripts (Value Iteration and Q-Learning, Gymnasium results or a local substitute, and the warehouse project), the plots, and the 2 to 3 page analysis."
    - weight: 3
      description: "Nothing extraneous"
      preemerging: "The submission includes build output, a virtual environment, large data files, a secret, or several old copies."
      beginning: "The submission includes several stray items (.DS_Store, __pycache__, .ipynb_checkpoints, duplicate or old versions)."
      progressing: "One or two stray files that do not affect the work."
      proficient: "Only the required items: no checkpoints, caches, virtual environments, data dumps, old copies or secrets."
    - weight: 3
      description: "Organization"
      preemerging: "The notebook or files are in no clear order, or cells fail when run top to bottom."
      beginning: "Some structure, but the order is hard to follow or the layout changes from section to section."
      progressing: "A clear structure with one inconsistency."
      proficient: "The notebook follows the stage order with a heading per stage, runs top to bottom without edits, and formatting is consistent."
    - weight: 3
      description: "Naming"
      preemerging: "Files and code have default or unclear names (Untitled.ipynb, final2.py, x1), and the names the assignment specifies are not used."
      beginning: "Some names are clear or follow the assignment, but others are generic, or the naming style is inconsistent."
      progressing: "The names the assignment specifies are followed (for example V, Q, policy, gamma, alpha, epsilon, episode), and any other names are clear and use one convention throughout, with one exception."
      proficient: "The names the assignment specifies are followed (for example V, Q, policy, gamma, alpha, epsilon, episode), and any other names are clear and use one convention throughout. No particular convention is required."
    - weight: 10
      description: "Use of first-draft feedback"
      preemerging: "No sign that the first-draft feedback was read, and the revision does not mention it."
      beginning: "The feedback is mentioned, but the revision changes little."
      progressing: "The revision changes things in response to the feedback, and a short note says what changed and why."
      proficient: "The revision responds to the feedback throughout, and a short reflection says what changed, what did not, and why."
tags:
  - reinforcement-learning
  - dynamic-programming
  - temporal-difference
  - exploration
---

# Overview

In Reinforcement Learning (RL), an **agent** interacts with an **environment** modeled as an MDP and seeks a policy maximizing expected return. You will implement **Value Iteration** and **Q-Learning** from scratch, then use a **library environment** (e.g., Gymnasium) to benchmark a baseline agent. Finally, you will complete a **creative challenge** that requires design decisions and analysis.

---

## Stage 0 — Setup

```python
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
np.set_printoptions(precision=4, suppress=True)
```

(Optional libraries for Stage 3):
```python
# You may need: pip install gymnasium
try:
    import gymnasium as gym
    HAS_GYM = True
except Exception as e:
    HAS_GYM = False
    print("Gymnasium not available; you can still complete Stages 1–2.")
```

---

## Stage 1 — From Scratch: Value Iteration on a Toy Gridworld

Let an MDP be $$(\mathcal{S}, \mathcal{A}, P, R, \gamma)$$ with discount $$\gamma\in[0,1)$$. The **Bellman optimality** update is
$$
V_{k+1}(s) \leftarrow \max_{a\in\mathcal{A}} \Big[ R(s,a) + \gamma \sum_{s'} P(s'\mid s,a) V_k(s') \Big].
$$

### 1.1 Gridworld Definition

We define a $$4\times4$$ grid with terminal states and a step cost.

```python
@dataclass
class Gridworld:
    H: int = 4
    W: int = 4
    terminals: tuple = (0, 15)
    step_cost: float = -1.0
    gamma: float = 0.95

    def states(self):
        return list(range(self.H*self.W))

    def actions(self):
        return [0,1,2,3]  # up,right,down,left

    def step(self, s, a):
        if s in self.terminals:
            return s, 0.0
        y, x = divmod(s, self.W)
        if a == 0: y = max(0, y-1)
        elif a == 1: x = min(self.W-1, x+1)
        elif a == 2: y = min(self.H-1, y+1)
        elif a == 3: x = max(0, x-1)
        s2 = y*self.W + x
        r = 0.0 if s2 in self.terminals else self.step_cost
        return s2, r
```

### 1.2 Value Iteration

```python
def value_iteration(env: Gridworld, theta=1e-6):
    S = env.states(); A = env.actions()
    V = np.zeros(len(S))
    policy = np.zeros(len(S), dtype=int)
    while True:
        delta = 0.0
        for s in S:
            v = V[s]
            q = []
            for a in A:
                s2, r = env.step(s, a)
                q.append(r + env.gamma * V[s2])
            V[s] = np.max(q)
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            break
    # Greedy policy
    for s in S:
        q = []
        for a in A:
            s2, r = env.step(s, a)
            q.append(r + env.gamma * V[s2])
        policy[s] = int(np.argmax(q))
    return V, policy

env = Gridworld()
V_star, pi_star = value_iteration(env)
print("V* (reshape):\n", V_star.reshape(env.H, env.W))
print("π* (0=U,1=R,2=D,3=L):\n", pi_star.reshape(env.H, env.W))
```

**Checkpoint:** Verify $$\lVert V_{k+1}-V_k \rVert_\infty$$ decreases and the policy arrows point toward terminal rewards.

---

## Stage 2 — From Scratch: Tabular Q-Learning

Q-Learning learns $Q^*(s,a)$ from samples without knowing $P$ or $R$:
$$
Q(s,a) \leftarrow Q(s,a) + \alpha \Big[ r + \gamma\max_{a'} Q(s',a') - Q(s,a) \Big].
$$

We run episodes on the same gridworld using \(\epsilon\)-greedy exploration.

```python
def run_q_learning(env: Gridworld, episodes=5000, alpha=0.1, gamma=0.95, eps_start=1.0, eps_end=0.05, eps_decay=0.995):
    S = len(env.states()); A = len(env.actions())
    Q = np.zeros((S, A))
    eps = eps_start
    returns = []
    for ep in range(episodes):
        s = np.random.randint(0, S)
        G = 0.0
        for t in range(500):
            if np.random.rand() < eps:
                a = np.random.randint(0, A)
            else:
                a = int(np.argmax(Q[s]))
            s2, r = env.step(s, a)
            Q[s,a] += alpha * (r + gamma * np.max(Q[s2]) - Q[s,a])
            s = s2
            G += r
            if s in env.terminals:
                break
        eps = max(eps_end, eps * eps_decay)
        returns.append(G)
    policy = np.argmax(Q, axis=1)
    return Q, policy, np.array(returns)

Q, pi_q, ret = run_q_learning(env, episodes=3000)
print("Policy from Q-Learning (reshaped):\n", pi_q.reshape(env.H, env.W))
plt.plot(ret, alpha=0.6); plt.title("Episode Return (Q-Learning)"); plt.xlabel("Episode"); plt.ylabel("Return"); plt.show()
```

**Checkpoint:** Compare $$\pi^*$$ from Value Iteration to the learned policy from Q-Learning. How many episodes are needed for near-optimal returns?

---

## Stage 3 — Library Baseline: Gymnasium Environment (FrozenLake-v1)

Train a simple tabular Q-Learning agent on **FrozenLake-v1** (slippery), if Gymnasium is available.

```python
if HAS_GYM:
    env = gym.make("FrozenLake-v1", is_slippery=True)
    nS = env.observation_space.n
    nA = env.action_space.n
    Q = np.zeros((nS, nA))

    def epsilon_greedy(Q, s, eps):
        return env.action_space.sample() if np.random.rand() < eps else int(np.argmax(Q[s]))

    episodes, alpha, gamma = 5000, 0.8, 0.99
    eps, eps_min, eps_decay = 1.0, 0.05, 0.999
    rewards = []

    for ep in range(episodes):
        s, _ = env.reset()
        done = False; G = 0.0
        while not done:
            a = epsilon_greedy(Q, s, eps)
            s2, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            Q[s,a] += alpha * (r + gamma * np.max(Q[s2]) - Q[s,a])
            s = s2; G += r
        eps = max(eps_min, eps * eps_decay)
        rewards.append(G)

    print("Average return (last 100):", np.mean(rewards[-100:]))
    plt.plot(np.convolve(rewards, np.ones(100)/100, mode="valid"))
    plt.title("FrozenLake Q-Learning (Moving Average Return)"); plt.xlabel("Episode"); plt.ylabel("Avg Return"); plt.show()
else:
    print("Gymnasium not available; skip this stage or replace with another local environment.")
```

**Checkpoint:** Report the moving-average return; adjust exploration and learning rates to improve stability.

---

## Stage 4 — Creative Mini-Project (Scaffold): **Warehouse Robot Navigator**

Design a small **warehouse grid** with moving hazards and a pickup/dropoff task. You will define the MDP, implement the reward structure, and train a Q-Learning agent. Instrument your code to analyze learning dynamics.

### 4.1 Environment Scaffold

```python
@dataclass
class Warehouse:
    H: int = 6
    W: int = 8
    pickup: tuple = (0, 0)
    dropoff: tuple = (5, 7)
    hazards_init: tuple = ((2,2), (3,5))
    gamma: float = 0.99
    step_cost: float = -0.01
    pickup_reward: float = 1.0
    drop_reward: float = 5.0
    hazard_penalty: float = -2.0

    def __post_init__(self):
        self.reset_hazards()

    def reset_hazards(self):
        self.hazards = list(self.hazards_init)

    def to_state(self, y, x, carrying):
        return y*self.W + x + (self.H*self.W)*carrying

    def from_state(self, s):
        cells = self.H*self.W
        carrying = 1 if s >= cells else 0
        s0 = s - cells if carrying else s
        y, x = divmod(s0, self.W)
        return y, x, carrying

    def step(self, s, a):
        # a: 0=up,1=right,2=down,3=left,4=pickup,5=drop
        y, x, carrying = self.from_state(s)
        if a == 0: y = max(0, y-1)
        elif a == 1: x = min(self.W-1, x+1)
        elif a == 2: y = min(self.H-1, y+1)
        elif a == 3: x = max(0, x-1)
        elif a == 4 and (y,x)==self.pickup and carrying==0:
            carrying = 1
        elif a == 5 and (y,x)==self.dropoff and carrying==1:
            # dropping off completes an episode
            s2 = self.to_state(y, x, 0)
            return s2, self.drop_reward, True

        s2 = self.to_state(y, x, carrying)
        r = self.step_cost

        # hazards move horizontally (wrap-around)
        self.hazards = [ (hy, (hx+1) % self.W) for (hy, hx) in self.hazards ]
        if (y,x) in self.hazards:
            r += self.hazard_penalty

        if (y,x)==self.pickup and carrying==1:
            r += self.pickup_reward

        done = False
        return s2, r, done

    @property
    def n_states(self):
        return self.H*self.W*2
    @property
    def n_actions(self):
        return 6
```

### 4.2 Q-Learning Scaffold

```python
def train_warehouse(episodes=5000, alpha=0.2, gamma=0.99, eps_start=1.0, eps_end=0.05, eps_decay=0.999):
    env = Warehouse()
    Q = np.zeros((env.n_states, env.n_actions))
    rng = np.random.default_rng(0)
    eps = eps_start
    ep_returns = []

    for ep in range(episodes):
        env.reset_hazards()
        # random start
        y, x = rng.integers(0, env.H), rng.integers(0, env.W)
        s = env.to_state(y, x, carrying=0)
        G = 0.0
        for t in range(1000):
            a = rng.integers(0, env.n_actions) if rng.random() < eps else int(np.argmax(Q[s]))
            s2, r, done = env.step(s, a)
            Q[s,a] += alpha * (r + gamma * np.max(Q[s2]) - Q[s,a])
            s = s2; G += r
            if done:
                break
        eps = max(eps_end, eps * eps_decay)
        ep_returns.append(G)

    return Q, np.array(ep_returns)

Qw, Rw = train_warehouse()
plt.plot(np.convolve(Rw, np.ones(100)/100, mode="valid"))
plt.title("Warehouse Navigator — Moving Avg Return")
plt.xlabel("Episode"); plt.ylabel("Avg Return"); plt.show()
```

### 4.3 Your Tasks

1. **Shaping & Hazards.** Adjust rewards (pickup/drop/penalty) and hazard motion to improve sample efficiency without reward hacking.  
2. **Exploration.** Compare \(\epsilon\)-greedy vs. softmax exploration; plot state visitation heatmaps.  
3. **Ablation.** Vary $$\alpha$$, $$\gamma$$, and hazard dynamics; quantify effects on convergence and final policy quality.  
4. **Policy Visualization.** Render the greedy policy over the grid for carrying/not-carrying.  
5. **Stretch.** Replace Q-Learning with **SARSA** and compare stability.

---

## What to Turn In

1. A notebook or scripts implementing **Value Iteration** and **Q-Learning** from scratch (Stages 1–2).  
2. Results for the **Gymnasium** task (Stage 3), or a substitute local environment if Gymnasium is unavailable.  
3. For the **creative project** (Stage 4): code, plots (returns, visitation), and a short analysis (2–3 pages) with ablations.  
4. Reproducibility: random seeds, hyperparameters, and clear documentation.
5. Submit everything as one ZIP file on the course Learning Management System (Canvas). Submit one ZIP per student.
6. Name files clearly and use the same naming convention throughout. This page requires no particular names.
7. Do not include downloaded datasets, model checkpoints, virtual environments, `__pycache__`, `.ipynb_checkpoints`, or OS and IDE files (`.DS_Store`, `.idea`, `.vscode`). If you submit a Git repository, add a `.gitignore` for them.

---
