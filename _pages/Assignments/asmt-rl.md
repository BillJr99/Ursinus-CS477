---
layout: assignment
permalink: Assignments/ReinforcementLearning
title: "Assignment: Reinforcement Learning - From Scratch, with Libraries, and a Creative Challenge"

info:
  points: 100
  goals:
    - Derive and implement core RL algorithms from first principles.
    - Implement tabular Value Iteration and Q-Learning from scratch on toy MDPs.
    - Use a library environment (e.g., Gymnasium) with a baseline RL agent.
    - Analyze exploration, convergence, and policy quality with clear metrics.
    - Complete a scaffolded creative RL mini-project.
  purpose: "To connect the Bellman equations to working agents: code Value Iteration and Q-Learning from scratch, train an agent in a library environment, and then improve an agent on a small problem of your own."
  tilt:
    task: "Build Value Iteration and Q-Learning on a gridworld, train a Gymnasium agent, then tune and analyze a warehouse robot."
    criteria: "I look for agents that converge to the policy value iteration finds, plots you refer to in words, and an analysis that ties each claim to your own numbers."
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
    - weight: 5
      description: "Stage 1.1: 4x4 gridworld (states, actions, terminals, step cost, transitions) and a printout or plot"
      preemerging: "The gridworld is defined only in part."
      beginning: "All parts are defined, but one is wrong or the grid is not shown."
      progressing: "Defined and shown, with one small gap."
      proficient: "Defined and shown, and you say why you chose it."
    - weight: 8
      description: "Stage 1.2: value iteration, with a figure of the convergence (max change per sweep) and the policy arrows"
      preemerging: "Missing, or no axis labels or legend."
      beginning: "Labeled, but does not show a falling delta and arrows that point toward the terminal rewards."
      progressing: "Labeled and shows a falling delta and arrows that point toward the terminal rewards, with one unclear part."
      proficient: "Labeled, shows a falling delta and arrows that point toward the terminal rewards, and your write-up refers to it."
    - weight: 10
      description: "Stage 2: tabular Q-learning with epsilon-greedy exploration, compared with value iteration"
      preemerging: "Incomplete or does not run."
      beginning: "Runs, but fails the optimal-policy check against value iteration (with the episodes needed for near-optimal returns reported), or is hardcoded."
      progressing: "Runs and passes the optimal-policy check against value iteration (with the episodes needed for near-optimal returns reported), with one small defect."
      proficient: "Runs, passes the optimal-policy check against value iteration (with the episodes needed for near-optimal returns reported), and your notebook shows how you checked."
    - weight: 8
      description: "Stage 3: FrozenLake-v1 (or a stated local substitute), with the moving-average return curve and tuning"
      preemerging: "Missing, or no axis labels or legend."
      beginning: "Labeled, but does not show the effect of the exploration and learning rates you adjusted."
      progressing: "Labeled and shows the effect of the exploration and learning rates you adjusted, with one unclear part."
      proficient: "Labeled, shows the effect of the exploration and learning rates you adjusted, and your write-up refers to it."
    - weight: 7
      description: "Stage 4.1 and 4.2: warehouse environment and Q-learning scaffold completed"
      preemerging: "Incomplete or does not run."
      beginning: "Runs, but fails the delivery check (a trained agent completes a delivery), or is hardcoded."
      progressing: "Runs and passes the delivery check (a trained agent completes a delivery), with one small defect."
      proficient: "Runs, passes the delivery check (a trained agent completes a delivery), and your notebook shows how you checked."
    - weight: 6
      description: "Stage 4.3: reward shaping and hazards: what you changed, the effect on sample efficiency, and why it is not reward hacking"
      preemerging: "A sentence or two with no evidence from your results."
      beginning: "Describes your results but names no plot, table or number from your run."
      progressing: "Cites specific numbers or plots from your run and explains the cause."
      proficient: "Cites specific numbers or plots, explains the cause, and says what you would change or test next."
    - weight: 7
      description: "Stage 4.3: epsilon-greedy versus softmax exploration, with a state visitation heatmap for each"
      preemerging: "Missing, or no axis labels or legend."
      beginning: "Labeled, but does not show how each method explores."
      progressing: "Labeled and shows how each method explores, with one unclear part."
      proficient: "Labeled, shows how each method explores, and your write-up refers to it."
    - weight: 7
      description: "Stage 4.3: ablation over several values of alpha, gamma and the hazard dynamics, with the effect on convergence and final policy quality"
      preemerging: "A sentence or two with no evidence from your results."
      beginning: "Describes your results but names no plot, table or number from your run."
      progressing: "Cites specific numbers or plots from your run and explains the cause."
      proficient: "Cites specific numbers or plots, explains the cause, and says what you would change or test next."
    - weight: 4
      description: "Stage 4.3: greedy policy drawn over the grid for carrying and not carrying"
      preemerging: "Missing, or no axis labels or legend."
      beginning: "Labeled, but does not show an arrow in every cell."
      progressing: "Labeled and shows an arrow in every cell, with one unclear part."
      proficient: "Labeled, shows an arrow in every cell, and your write-up refers to it."
    - weight: 4
      description: "Short analysis (2 to 3 pages) of the creative project with ablations"
      preemerging: "A sentence or two with no evidence from your results."
      beginning: "Describes your results but names no plot, table or number from your run."
      progressing: "Cites specific numbers or plots from your run and explains the cause."
      proficient: "Cites specific numbers or plots, explains the cause, and says what you would change or test next."
    - weight: 5
      description: "Submitted on time"
      preemerging: "Not submitted before it closes, 10 days after the due date."
      beginning: "Submitted two or more days late, before it closes. The 10% per day late penalty also applies."
      progressing: "Submitted up to one day late. The 10% late penalty also applies."
      proficient: "Submitted on or before the due date and time."
    - weight: 3
      description: "Submission logistics"
      preemerging: "Wrong place or format, or split across several submissions."
      beginning: "Right place, but a wrong file type, several submissions, or links that do not open."
      progressing: "One submission with the right file types, with one broken link."
      proficient: "One submission on Canvas, right file types, every link opens."
    - weight: 4
      description: "Documented"
      preemerging: "Almost no comments or notes."
      beginning: "Some comments, but a reader cannot tell how to run it."
      progressing: "Code has docstrings or comments on each function, markdown notes explain each stage, and seeds, hyperparameters and library versions are listed, with one gap."
      proficient: "Code has docstrings or comments on each function, markdown notes explain each stage, seeds, hyperparameters and library versions are listed, and a reader can run it from the instructions alone."
    - weight: 3
      description: "All required files included"
      preemerging: "More than half of the items are missing."
      beginning: "One or two items are missing, empty, or will not open."
      progressing: "Every item is present, but one is incomplete."
      proficient: "Every item in What to Turn In is present, opens, and is complete: the notebook or scripts (Value Iteration and Q-Learning, the Gymnasium results or a local substitute, and the warehouse project), the plots, and the 2 to 3 page analysis."
    - weight: 3
      description: "Nothing extraneous"
      preemerging: "Build output, a virtual environment, large data files, a secret, or several old copies."
      beginning: "Several stray items (.DS_Store, __pycache__, .ipynb_checkpoints, old versions)."
      progressing: "One or two stray files that do not affect the work."
      proficient: "Only the required items, with no checkpoints, caches, environments, data dumps, old copies or secrets."
    - weight: 3
      description: "Well organized"
      preemerging: "The notebook or files are in no clear order, or cells fail when run top to bottom."
      beginning: "Some structure, but the order is hard to follow or the layout changes from section to section."
      progressing: "A clear structure with one inconsistency."
      proficient: "The notebook follows the stage order with a heading per stage, runs top to bottom without edits, and formatting is consistent."
    - weight: 3
      description: "Properly named"
      preemerging: "Default or unclear names (Untitled.ipynb, final2.py, x1), and the specified names are not used."
      beginning: "Some names are clear, but others are generic or the style changes from file to file."
      progressing: "The names the assignment specifies are followed (V, Q, policy, gamma, alpha, epsilon, episode). Files say whose work they are and which assignment, in the same convention as your other course files, and any other names are clear and consistent. One exception."
      proficient: "The names the assignment specifies are followed (V, Q, policy, gamma, alpha, epsilon, episode). Files say whose work they are and which assignment, in the same convention as your other course files, and any other names are clear and consistent."
    - weight: 10
      description: "Use of first-draft feedback"
      preemerging: "No sign the feedback was read."
      beginning: "The feedback is mentioned, but little changes."
      progressing: "The revision changes things in response to the feedback, and a short note says what changed and why."
      proficient: "The revision responds to the feedback throughout, and a short reflection says what changed, what did not, and why."
tags:
  - reinforcement-learning
  - dynamic-programming
  - temporal-difference
  - exploration
---

## What to Do

Work in one notebook and run the stages in order. In RL, an **agent** acts in an **environment** (an MDP) and learns a policy that maximizes its expected return. Set a random seed (for example `np.random.seed(0)`) and list your library versions in the first cell. The [Reinforcement Learning tutorial]({{ site.baseurl }}/Tutorials/ReinforcementLearning) works value iteration and Q-learning by hand and then in Gymnasium.

### Stage 0: Setup

Paste this into your first cell. Gymnasium (`pip install gymnasium`) is only for Stage 3; if it will not install, use a simple environment you write yourself and say so.

```python
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
np.random.seed(0)                  # the page asks for a seed; this makes Stages 2 and 3 reproducible
np.set_printoptions(precision=4, suppress=True)
```

```python
# You may need: pip install gymnasium
try:
    import gymnasium as gym
    HAS_GYM = True
except Exception as e:
    HAS_GYM = False
    print("Gymnasium not available; you can still complete Stages 1-2.")
```

### Stage 1: Value Iteration on a gridworld

An MDP is $$(\mathcal{S}, \mathcal{A}, P, R, \gamma)$$ with discount $$\gamma\in[0,1)$$. Value iteration repeats the **Bellman optimality** update until the values stop changing:

$$
V_{k+1}(s) \leftarrow \max_{a\in\mathcal{A}} \Big[ R(s,a) + \gamma \sum_{s'} P(s'\mid s,a) V_k(s') \Big].
$$

1. Read the 4x4 gridworld. Which states are terminal, and what does a step cost? Print or plot the grid.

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

{:start="2"}
2. Run value iteration, plot the largest change per sweep (`delta`), and draw the greedy policy as arrows. `delta` should fall, and the arrows should point toward the terminal states.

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

### Stage 2: Tabular Q-Learning

Q-Learning learns $$Q^*(s,a)$$ from samples, without knowing $$P$$ or $$R$$:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \Big[ r + \gamma\max_{a'} Q(s',a') - Q(s,a) \Big].
$$

1. Run it on the same gridworld with \(\epsilon\)-greedy exploration.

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

{:start="2"}
2. Compare the learned policy to $$\pi^*$$. How many episodes does it take to reach near-optimal returns? Report that number.

### Stage 3: A library environment (FrozenLake-v1)

1. Train a tabular Q-Learning agent on the slippery FrozenLake.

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

{:start="2"}
2. Report the moving-average return. Change the exploration and learning rates, plot what happens, and say which setting is most stable.

### Stage 4: Creative mini-project, a warehouse robot

A robot picks up an item and drops it off while hazards move across the grid. You shape the rewards, train the agent, and study how it learns.

1. Read the environment. Where do the hazards move, and when does an episode end?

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

{:start="2"}
2. Train the agent and plot its moving-average return.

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
plt.title("Warehouse Navigator - Moving Avg Return")
plt.xlabel("Episode"); plt.ylabel("Avg Return"); plt.show()
```

{:start="3"}
3. Do these tasks, and back every claim with a plot, table, or number from your run.
   1. **Shaping and hazards.** Change the rewards and the hazard motion to learn faster, without reward hacking (scoring points in a way you did not intend).
   2. **Exploration.** Compare \(\epsilon\)-greedy and softmax, with a state visitation heatmap for each.
   3. **Ablation.** Vary $$\alpha$$, $$\gamma$$, and the hazard dynamics, and measure the effect on convergence and final policy quality.
   4. **Policy view.** Draw the greedy policy over the grid, once carrying and once not carrying.
   5. **Stretch (optional).** Replace Q-Learning with **SARSA** and compare stability.
4. Write a short analysis (2 to 3 pages): what you changed, what the ablations showed, and what you would try next.
5. Submit a first draft by its due date and use its feedback in your final draft.

## What to Turn In

Submit one ZIP on Canvas per student. Name files so they say whose work they are and which assignment, in the same convention as your other course files. It holds:

1. A notebook or scripts with **Value Iteration** and **Q-Learning** from scratch (Stages 1-2).
2. Your Gymnasium results (Stage 3), or the local environment you used instead.
3. The warehouse project (Stage 4): code, plots (returns, visitation), and the 2 to 3 page analysis with ablations.
4. Seeds, hyperparameters, and library versions, with clear comments.

Leave out downloaded datasets, model checkpoints, virtual environments, `__pycache__`, `.ipynb_checkpoints`, and OS and IDE files (`.DS_Store`, `.idea`, `.vscode`). In a Git repository, add a `.gitignore` for them.

## How It Is Graded

The rubric has a row for each stage and each part of the analysis, then rows for timing, files, and use of the first-draft feedback.

## Self-Check

- [ ] `delta` falls and the arrows point toward the terminal states.
- [ ] Your Q-Learning policy is close to the value iteration policy, and you report the episode count.
- [ ] Every plot has axis labels and a legend, and your write-up refers to it.
- [ ] The notebook runs top to bottom, and the ZIP holds only the required items.
