---
layout: textbook
permalink: /Tutorials/ReinforcementLearning
title: "CS477: Reinforcement Learning with Value Iteration, Q-Learning and Gymnasium"

info:
  coursenum: CS477
  eyebrow: "Tutorial"
  numbering: false
  objectives:
    - "Computed the value of a small MDP by hand with the Bellman optimality equation"
    - "Applied value iteration and read off the greedy policy"
    - "Worked the Q-learning update by hand and explained what it needs that value iteration does not"
    - "Trained an agent in a Gymnasium environment and plotted a moving-average return"

tags:
  - reinforcement-learning
  - assignment-companion
---

## Learning Goals

By the end of this page you can compute a small MDP by hand, run value iteration, work the Q-learning update, and
train an agent in Gymnasium. The class deck argues why the three methods are answers to one question; this page
works the numbers.

## A three-state corridor

States $$0, 1, 2$$. State $$2$$ is terminal. From state $$0$$ you may go left (stay at $$0$$) or right (to $$1$$).
From state $$1$$ you may go left (to $$0$$) or right (to $$2$$). Every step costs $$-1$$, and the terminal state pays
$$0$$. Discount $$\gamma = 0.9$$.

## Value iteration by hand

The Bellman optimality equation is

$$V^*(s) = \max_a \Big[ R(s,a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^*(s') \Big].$$

Work from the terminal. $$V^*(2) = 0$$. At state $$1$$:

- go right to $$2$$: $$-1 + 0.9 \cdot 0 = -1$$
- go left to $$0$$: $$-1 + 0.9 \cdot V^*(0)$$

At state $$0$$:

- go left (stay): $$-1 + 0.9 \cdot V^*(0)$$
- go right to $$1$$: $$-1 + 0.9 \cdot V^*(1)$$

Guess that the right move wins at state $$1$$, so $$V^*(1) = -1$$. Then at state $$0$$ the right move gives
$$-1 + 0.9 \cdot (-1) = -1.9$$ and the left move gives $$-1 + 0.9 \cdot (-1.9) = -2.71$$. The right move wins, so
$$V^*(0) = -1.9$$. The optimal values are $$V^* = [-1.9, -1, 0]$$ and the optimal policy is **right, right**.

Value iteration computes the same thing by repeating the update until the values stop moving:

```python
import numpy as np

gamma = 0.9
# transitions[s][a] = [(probability, next_state, reward), ...]
transitions = {
    0: {0: [(1.0, 0, -1.0)], 1: [(1.0, 1, -1.0)]},
    1: {0: [(1.0, 0, -1.0)], 1: [(1.0, 2, -1.0)]},
    2: {0: [(1.0, 2, 0.0)]},
}
V = np.zeros(3)
for _ in range(100):
    new = np.zeros(3)
    for s in transitions:
        new[s] = max(sum(p * (r + gamma * V[s2]) for p, s2, r in transitions[s][a])
                     for a in transitions[s])
    if np.max(np.abs(new - V)) < 1e-9:
        V = new
        break
    V = new
print("V*:", np.round(V, 3))
```

Output:

```
V*: [-1.9 -1.   0. ]
```

## Q-learning by hand

Q-learning learns $$Q^*(s,a)$$ from samples, without the transition probabilities:

$$Q(s,a) \leftarrow Q(s,a) + \alpha \big[ r + \gamma \max_{a'} Q(s',a') - Q(s,a) \big].$$

Start with $$Q = 0$$ everywhere, $$\alpha = 0.5$$, $$\gamma = 0.9$$. Suppose the agent is in state $$1$$, goes right
to $$2$$, and gets $$r = -1$$:

$$Q(1, \text{right}) \leftarrow 0 + 0.5 \big[ -1 + 0.9 \cdot 0 - 0 \big] = -0.5.$$

Now suppose it is in state $$0$$, goes right to $$1$$, and gets $$r = -1$$. The best action at state $$1$$ is still
the **untried** left action at $$0$$, not the tried right action at $$-0.5$$:

$$Q(0, \text{right}) \leftarrow 0 + 0.5 \big[ -1 + 0.9 \cdot \max(0, -0.5) - 0 \big] = 0.5 \cdot (-1) = -0.5.$$

The untried $$Q(0, \text{left}) = 0$$ looks better than the tried $$-0.5$$. That is the optimistic start: an
untried action is worth $$0$$, which beats any negative sample. After left is tried once (it stays at $$0$$ and
gets $$r = -1$$):

$$Q(0, \text{left}) \leftarrow 0 + 0.5 \big[ -1 + 0.9 \cdot \max(0, -0.5) - 0 \big] = -0.5.$$

Output of the three updates:

```
after (1, right): [[0.0, 0.0], [0.0, -0.5]]
after (0, right): [[0.0, -0.5], [0.0, -0.5]]
after (0, left):  [[-0.5, -0.5], [0.0, -0.5]]
```

The values move toward the value-iteration answer as the agent visits states. The difference is that value
iteration sweeps every state with the model in hand, while Q-learning touches only the states the agent actually
visits.

## Gymnasium

Gymnasium gives you the environment so you do not write the transition table. `reset` starts an episode, `step`
returns `(state, reward, terminated, truncated, info)`, and the action space tells you how many actions there are.
Seed only the first reset. The run then repeats exactly, and each episode still gets its own random slips.

```python
import numpy as np
import gymnasium as gym

env = gym.make("FrozenLake-v1", is_slippery=True)
nS, nA = env.observation_space.n, env.action_space.n
Q = np.zeros((nS, nA))

alpha, gamma, episodes = 0.8, 0.99, 2000
eps, eps_min, eps_decay = 1.0, 0.05, 0.999
rng = np.random.default_rng(0)
rewards = []

for ep in range(episodes):
    s, _ = env.reset(seed=0 if ep == 0 else None)
    done, G = False, 0.0
    while not done:
        a = int(rng.integers(nA)) if rng.random() < eps else int(np.argmax(Q[s]))
        s2, r, terminated, truncated, _ = env.step(a)
        done = terminated or truncated
        Q[s, a] += alpha * (r + gamma * np.max(Q[s2]) - Q[s, a])
        s, G = s2, G + r
    eps = max(eps_min, eps * eps_decay)
    rewards.append(G)

print("Average return, last 100 episodes:", round(float(np.mean(rewards[-100:])), 3))
```

Output (with `gymnasium` installed):

```
Average return, last 100 episodes: 0.2
```

The [RL from-scratch notebook](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/RL_FromScratch_ToyGridworld.ipynb)
and the [Q-learning versus value iteration notebook](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/QLearning_vs_ValueIteration_Gridworld.ipynb)
run the same comparison on a larger grid.

## You've succeeded when

- You can compute $$V^*$$ for the three-state corridor without the code.
- You can state one thing value iteration needs that Q-learning does not.
- You can run the Gymnasium loop and explain what `terminated` and `truncated` mean.

## Try this

- Change $$\gamma$$ to $$0.5$$ in the corridor and recompute $$V^*$$ by hand. Does the policy change?
- In the Gymnasium loop, turn off slipping and compare the average return. It should rise to about 0.9.

## Links

- [Reinforcement Learning class deck]({{ site.lia_viewer_url }}{{ site.raw_pages_url }}Activities/liascript-rl.md).
- [RL from-scratch notebook](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/RL_FromScratch_ToyGridworld.ipynb).
- [Assignment: Reinforcement Learning]({{ site.baseurl }}/Assignments/ReinforcementLearning): Stage 1 is value
  iteration, Stage 2 is Q-learning, Stage 3 is Gymnasium.
