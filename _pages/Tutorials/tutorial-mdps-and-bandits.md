---
layout: textbook
permalink: /Tutorials/MDPsAndBandits
title: "CS477: MDPs and Bandits, Value Iteration and UCB1 by Hand"

info:
  coursenum: CS477
  eyebrow: "Tutorial"
  numbering: false
  objectives:
    - "Wrote the Bellman optimality equation for a two-state MDP and solved it by hand"
    - "Ran value iteration on the same MDP and read off the greedy policy"
    - "Computed one UCB1 step by hand and explained the bonus term"
    - "Compared epsilon-greedy and UCB1 on a three-armed bandit"

tags:
  - mdps
  - bandits
  - assignment-companion
---

## Learning Goals

By the end of this page you can solve a tiny MDP by hand and compute one bandit step. The class deck argues the
model; this page works the arithmetic. Value iteration, forward-backward and the longer bandit exercises are in the
[MDP, HMM and Bandit practice deck]({{ site.lia_viewer_url }}{{ site.raw_pages_url }}Activities/liascript-mdphmmbandits-practice.md).

## A two-state MDP

States 0 and 1. State 1 is terminal with value 0. From state 0 there are two actions:

- **stay**: remain in 0 with reward $$0.2$$
- **go**: move to 1 with reward $$5$$

Discount $$\gamma = 0.9$$. The Bellman optimality equation is

$$V^*(s) = \max_a \Big[ R(s,a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^*(s') \Big].$$

At state 0:

$$V^*(0) = \max\big(0.2 + 0.9\, V^*(0),\ 5 + 0.9 \cdot 0\big).$$

Check the **go** value: $$V^*(0) = 5$$. Then the **stay** value is $$0.2 + 0.9 \cdot 5 = 4.7$$, which is smaller.
So $$V^*(0) = 5$$ and the optimal policy is **go**. (Staying forever would pay $$0.2/(1 - 0.9) = 2$$, even less.)

## Value iteration

Start with $$V = [0, 0]$$ and apply the update until the values settle:

1. Sweep 1: $$V(0) = \max(0.2 + 0, 5) = 5$$, $$V(1) = 0$$.
2. Sweep 2: $$V(0) = \max(0.2 + 0.9 \cdot 5, 5) = \max(4.7, 5) = 5$$. Stable.

Value iteration reaches the same answer as solving the equation. For larger MDPs you cannot solve by hand, so the
sweep is the method.

## One UCB1 step by hand

Three arms with estimated means $$0.3, 0.5, 0.6$$, each pulled once ($$N_a = 1$$). At step $$t = 3$$, the UCB1
score is

$$\hat\mu_a + \sqrt{\frac{2 \ln t}{N_a}}.$$

The bonus is $$\sqrt{2 \ln 3} = \sqrt{2 \cdot 1.0986} = 1.482$$ for every arm, so the scores are
$$1.782, 1.982, 2.082$$. UCB1 pulls the third arm. An arm pulled many times has a large $$N_a$$, so its bonus
shrinks, and the score falls back on its empirical mean.

## The same in Python

```python
import numpy as np

# Value iteration on the two-state MDP
gamma = 0.9
V = np.zeros(2)
for _ in range(100):
    V_new = np.array([
        max(0.2 + gamma * V[0], 5.0),
        0.0,
    ])
    if np.max(np.abs(V_new - V)) < 1e-12:
        V = V_new
        break
    V = V_new
print("V*:", V)

# UCB1 on three Bernoulli arms
rng = np.random.default_rng(0)
mus = np.array([0.3, 0.5, 0.6])
K, T = len(mus), 500
success = np.zeros(K)
pulls = np.zeros(K)
reward_sum = 0.0
for a in range(K):
    r = float(rng.random() < mus[a])
    success[a] += r; pulls[a] += 1; reward_sum += r
for t in range(K + 1, T + 1):
    est = success / pulls
    ucb = est + np.sqrt(2 * np.log(t) / pulls)
    a = int(np.argmax(ucb))
    r = float(rng.random() < mus[a])
    success[a] += r; pulls[a] += 1; reward_sum += r
regret = T * mus.max() - reward_sum
print("estimated means:", np.round(success / pulls, 3), "regret:", round(regret, 2))
```

Output:

```
V*: [5. 0.]
estimated means: [0.333 0.431 0.575] regret: 44.0
```

## You've succeeded when

- You can solve the two-state MDP by hand and say whether the optimal policy is stay or go.
- You can compute the UCB1 bonus for $$t = 3$$ and pick the arm it pulls.
- You can say what the bonus does to an arm that has been pulled many times.

## Try this

- Change the stay reward to $$0.6$$ and re-solve the MDP. Does the policy flip? What is the threshold?
- In the bandit loop, make the three true means $$0.5, 0.55, 0.6$$ and compare the regret with the original run.

## Links

- [MDPs, HMMs and Bandits class deck]({{ site.lia_viewer_url }}{{ site.raw_pages_url }}Activities/liascript-mdphmmbandits.md).
- [MDP, HMM and Bandit practice deck]({{ site.lia_viewer_url }}{{ site.raw_pages_url }}Activities/liascript-mdphmmbandits-practice.md): value
  iteration, policy iteration, bandit regret and the exercises.
- [Bandit notebook](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/ProjectFunding_MultiArmedBandit_FromScratch.ipynb).
