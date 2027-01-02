<!--
author:   William M. Mongan
language: en
narrator: US English Male
comment:  Render via https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-rl.md
import:   https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md
link:     https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-5
           https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap
-->

# Reinforcement Learning: Value Iteration, Q-Learning, and Genetic Algorithms

An agent acts, sees what happens, and learns what to do next. Today we compare three ways to get there: dynamic programming (value iteration), temporal-difference learning (Q-learning) and evolutionary search (genetic algorithms).

**By the end of today you can:**

- Name the parts of an MDP and write the discounted return
- Explain a value function and the Bellman optimality equation
- Run value iteration, and say what it needs to know that Q-learning does not
- Write the Q-learning update and explain epsilon-greedy exploration
- Describe how a genetic algorithm searches for a policy without gradients

<details><summary>Speaker notes</summary>

We have already asked a program to improve by itself, in genetic algorithms and bandits. The difference here is that no one hands the agent a label. It only gets a reward, and often a late one. Keep that in mind and the three methods will feel like three answers to one question.

</details>

## How Today Runs

| Part | What your team does |
|---|---|
| The RL setup | Name the parts of a small MDP |
| Value iteration | Read one backup and say what it improves |
| Q-learning | Write the update and say when it is used |
| Tables to networks | Say why a table stops working on images |
| Putting it together | Compare the three methods on one task |

**Do:** Move to your team and rotate roles (Manager, Recorder, Presenter, Reflector). The Recorder keeps the team's list of the three methods' trade-offs.

<details><summary>Speaker notes</summary>

The plan is the shape of the meeting, not a minute-by-minute script. Let a team that is productive stay on a part a little longer.

</details>

## Notebooks

**RL from scratch (toy gridworld)**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/RL_FromScratch_ToyGridworld.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-rl-fromscratch-toygridworld-1): [cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-rl-fromscratch-toygridworld-1) [cell 6](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-rl-fromscratch-toygridworld-6) [cell 7](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-rl-fromscratch-toygridworld-7) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-rl-fromscratch-toygridworld-8) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-rl-fromscratch-toygridworld-9) <!-- code-viz link -->

**Q-learning vs. value iteration (gridworld)**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/QLearning_vs_ValueIteration_Gridworld.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-qlearning-vs-valueiteration-gridworld-1): [cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-qlearning-vs-valueiteration-gridworld-1) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-qlearning-vs-valueiteration-gridworld-8) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-qlearning-vs-valueiteration-gridworld-9) [cell 10](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-qlearning-vs-valueiteration-gridworld-10) [cell 11](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-qlearning-vs-valueiteration-gridworld-11) [cell 12](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-qlearning-vs-valueiteration-gridworld-12) <!-- code-viz link -->

**Genetic algorithm from scratch**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/GeneticAlgorithm_FromScratch_ToyExample.ipynb)

**Discuss:** The three notebooks match the three methods. Which one do you think will need the most information about the world?

**Do:** Open the toy gridworld notebook and keep it beside the slides.

<details><summary>Speaker notes</summary>

Students will meet all three methods on the same kind of grid, which makes the comparison fair. Tell them to open the notebooks now so that nobody waits for Colab later.

</details>

## The RL Setup

An **agent** interacts with an **environment** modeled as a **Markov Decision Process (MDP)**. At each step $t$ the agent:

- observes a state $S_t$
- chooses an action $A_t$
- receives a reward $R_{t+1}$
- moves to a state $S_{t+1}$

It wants a policy that maximizes the discounted return:

$$
G_t = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}, \quad 0 \leq \gamma < 1
$$

**Discuss:** What does a $\gamma$ close to 0 make the agent care about? And a $\gamma$ close to 1?

**Do:** In a gridworld with a reward of $+1$ at the goal, write the return for a path of three steps with $\gamma = 0.9$.

<details><summary>Speaker notes</summary>

Take answers to the Discuss from a few teams before moving on. Listen for the words "now" and "later". For the Do, walk the room and check that students discount each step by a different power of gamma. A common slip is to discount the first reward too. Ask them to compare the return of a three-step path with a five-step path.

</details>

## Two On-Ramps

Watch one before we use the math. The first has no equations. The second uses the notation in this module.

[![Reinforcement Learning from scratch](https://img.youtube.com/vi/vXtfdGphr3c/0.jpg)](https://www.youtube.com/watch?v=vXtfdGphr3c)

*Video summary (text equivalent):* a short animated cartoon that builds RL intuition with no equations. An agent tries actions, gets rewards, and gradually prefers what worked. It ends with how the same trial-and-error loop, scaled up, trained AlphaGo.

[![Reinforcement Learning, by the Book (Mutual Information)](https://img.youtube.com/vi/NFo9v_yKQXA/0.jpg)](https://www.youtube.com/watch?v=NFo9v_yKQXA)

*Video summary (text equivalent):* a visual walkthrough of the standard (Sutton and Barto) formalism: states, actions, rewards, returns, policies and value functions. It matches the notation used throughout this module, with gridworld animations for each definition.

**Discuss:** Which part of the cartoon was a state, which was an action and which was a reward?

**Do:** Pick one video, and write two terms it used that you could now define.

<details><summary>Speaker notes</summary>

If time is short, show a minute of each and assign the rest. The goal is vocabulary, so listen for state, action, reward and policy.

</details>

## Value Functions

The **state-value** and **action-value** functions under a policy $\pi$ are

$$
V^{\pi}(s) = \mathbb{E}_{\pi}[G_t \mid S_t = s], \qquad Q^{\pi}(s,a) = \mathbb{E}_{\pi}[G_t \mid S_t = s, A_t = a].
$$

The Bellman expectation equation says a state's value is the average over actions and next states of reward plus discounted next value:

$$
V^{\pi}(s) = \sum_a \pi(a \mid s) \sum_{s'} P(s' \mid s,a) \big[R(s,a,s') + \gamma V^{\pi}(s')\big].
$$

The optimal values satisfy

$$
V^*(s) = \max_a Q^*(s,a), \quad Q^*(s,a) = \sum_{s'} P(s' \mid s,a) \big[R(s,a,s') + \gamma \max_{a'} Q^*(s',a')\big].
$$

**Discuss:** Why does the right side of $V^{\pi}$ contain $V^{\pi}$ again?

**Do:** On a one-dimensional corridor with a goal at one end, write the Bellman equation for the cell next to the goal.

<details><summary>Speaker notes</summary>

Ask a couple of teams to say the Discuss answer in their own words. Then let teams attempt the corridor equation. Stop here for questions, because the next two slides depend on this one. Watch for students who write the equation for the goal cell itself instead of its neighbor.

</details>

## Value Iteration

Value iteration applies the Bellman optimality operator until the values stop changing:

$$
V_{k+1}(s) \leftarrow \max_a \Big[R(s,a) + \gamma \sum_{s'} P(s' \mid s,a) V_k(s') \Big].
$$

It converges to $V^*$, and the optimal policy is $\pi^*(s) = \arg\max_a Q^*(s,a)$.

```python
import numpy as np

gamma = 0.9
V = np.zeros(num_states)
for i in range(1000):
    delta = 0
    for s in range(num_states):
        v = V[s]
        V[s] = max(sum(p*(r + gamma*V[s2]) for (p,s2,r) in transitions[s][a])
                   for a in actions)
        delta = max(delta, abs(v - V[s]))
    if delta < 1e-6: break
policy = {s: np.argmax([sum(p*(r + gamma*V[s2]) for (p,s2,r) in transitions[s][a])
                        for a in actions]) for s in range(num_states)}
```

**Discuss:** Which lines of this code use the transition probabilities? What would happen if we did not know them?

**Do:** Run it in the notebook, and print `V` after 1, 2 and 5 sweeps.

<details><summary>Speaker notes</summary>

Have students point at lines in the code for the Discuss, and ask them to say what they would need to change if the table were missing. For the Do, ask them to describe in words how the values change from sweep to sweep. This sets up the comparison with Q-learning on the next slide.

</details>

## Q-Learning

Q-learning learns $Q^*(s,a)$ **without knowing** the transition probabilities or the reward function. After each step it nudges $Q$ toward what it just saw:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \big[R + \gamma \max_{a'} Q(s',a') - Q(s,a)\big]
$$

Here $\alpha$ is the learning rate and $\gamma$ is the discount. To explore, the agent usually picks a random action with probability $\epsilon$ and the best-known action otherwise ($\epsilon$-greedy).

```
Initialize Q(s,a) arbitrarily
for each episode:
    Initialize s
    repeat until terminal:
        Choose a from s using ε-greedy(Q)
        Take action a, observe r, s'
        Q[s,a] ← Q[s,a] + α [r + γ max_a' Q[s',a'] − Q[s,a]]
        s ← s'
```

**Discuss:** What would happen with $\epsilon = 0$ from the start?

**Do:** Trace two steps of the loop on a four-cell corridor, starting from $Q = 0$ everywhere.

<details><summary>Speaker notes</summary>

Ask students to compare the loops in the two methods before you say anything. For the trace, check that they update only the one cell the agent just visited. Listen for "it never tries anything new" as an answer to the Discuss, and follow up by asking what the agent would be missing out on.

</details>

## Comparing the Two

The Q-learning vs. value iteration notebook runs both on the same gridworld and plots convergence. Watch how Q-learning slowly approximates the $Q^*$ that value iteration computes exactly.

Which statement is **true** about Q-learning?

[(X)] It does not require knowledge of transition probabilities.
[( )] It requires a known reward model.
[( )] It computes exact expectations instead of samples.

**Discuss:** When would you choose value iteration anyway?

**Do:** Run the notebook and record how many Q-learning episodes it takes to match the value-iteration policy.

<details><summary>Speaker notes</summary>

Ask for answers to the Discuss from a few teams. Listen for reasons that mention what you know about the world and how large the state space is. Give them a few minutes with the notebook, and ask them to compare their episode counts across teams.

</details>

## From Tables to Neural Networks

When the state space is large or continuous, we approximate $Q(s,a)$ with a neural network (a **Deep Q-Network**) and minimize

$$
L(\theta) = \mathbb{E}_{(s,a,r,s')} \big[(r + \gamma \max_{a'} Q(s', a'; \theta^-) - Q(s,a;\theta))^2\big].
$$

Three ideas keep it stable: an **experience replay buffer**, a **target network** ($\theta^-$) and an $\epsilon$-decay schedule.

Two deeper dives, if you want them:

[![Reinforcement Learning with Neural Networks: Essential Concepts (StatQuest)](https://img.youtube.com/vi/9hbQieQh7-o/0.jpg)](https://www.youtube.com/watch?v=9hbQieQh7-o)

*Video summary (text equivalent):* StatQuest explains, at the concept level, how a neural network can serve as a policy, mapping states to action probabilities, and how rewards tell us *which direction* to nudge the network's weights. This is the idea behind policy-gradient methods.

[![Reinforcement Learning with Neural Networks: Mathematical Details (StatQuest)](https://img.youtube.com/vi/DVGmsnxB2UQ/0.jpg)](https://www.youtube.com/watch?v=DVGmsnxB2UQ)

*Video summary (text equivalent):* the companion video works one weight update end to end. It backpropagates through the policy network exactly as you will see in the neural networks module, but with the reward signal standing in for a supervised label. Watch it after the Essential Concepts video.

**Discuss:** Why would a Q-table be a problem for a game with a screen full of pixels?

**Do:** Find the loss above in terms of the Q-learning update. Which part is the "target"?

<details><summary>Speaker notes</summary>

Give a minute for the Discuss, and ask them to estimate the number of states in a small image. For the Do, have teams point at the pieces of the loss and name each one. Then ask what makes the target hard for a network to chase, and use that to introduce the replay buffer and the target network.

</details>

## Genetic Algorithms

A **genetic algorithm (GA)** is an evolutionary search. It evolves a population of candidates with three operators:

- **Selection:** the fittest survive.
- **Crossover:** two parents combine.
- **Mutation:** random changes keep diversity.

A GA can optimize a policy with no gradients and no differentiable model.

```python
import numpy as np

def fitness(policy):
    return evaluate_policy(policy)  # environment reward

def crossover(p1, p2):
    point = np.random.randint(len(p1))
    return np.concatenate((p1[:point], p2[point:]))

def mutate(child, rate=0.05):
    mask = np.random.rand(len(child)) < rate
    child[mask] += np.random.normal(0, 0.1, mask.sum())
    return np.clip(child, -1, 1)

population = [np.random.uniform(-1,1,policy_dim) for _ in range(50)]
for generation in range(100):
    scores = np.array([fitness(p) for p in population])
    elite_idx = np.argsort(scores)[-10:]
    new_pop = [population[i] for i in elite_idx]
    while len(new_pop) < 50:
        p1, p2 = np.random.choice(new_pop, 2, replace=False)
        child = mutate(crossover(p1, p2))
        new_pop.append(child)
    population = new_pop
```

**Discuss:** What plays the role of the reward here? What plays the role of exploration?

**Do:** Open the GA notebook and watch the best fitness over generations.

<details><summary>Speaker notes</summary>

Ask teams to match each piece of the GA to a piece of Q-learning for the Discuss. Listen for confusion about where randomness enters. In the notebook, ask them to describe what the best-fitness curve does and whether it ever goes down.

</details>

## Putting Them Together

What is the **primary difference** between Q-learning and Genetic Algorithms?

[(X)] Q-learning updates values using temporal differences; GAs evolve populations of policies.
[( )] Both rely on explicit model gradients.
[( )] GAs require exact transition probabilities.

| Method | Type | Exploration | Model-free | Key advantage |
|--------|------|-------------|------------|---------------|
| Value iteration | DP | Full state sweeps | No | Exact for small MDPs |
| Q-learning | TD | $\epsilon$-greedy sampling | Yes | Learns from experience |
| Genetic algorithm | Evolutionary | Population diversity | Yes | No gradient needed |

**Hybrids** mix them: evolve hyperparameters or initial network weights for Q-learning, alternate gradient steps with evolutionary ones, or evolve architectures directly (neuroevolution, such as NEAT).

**Discuss:** Pick one task (a robot arm, a board game, an elevator controller). Which method would you start with, and why?

**Do:** Choose one exercise to try after class:

1. Add asynchronous (online) updates to Q-learning.
2. Add softmax action selection, and compare learning stability.
3. Evolve a policy with a GA on the same gridworld, and compare convergence speed.
4. Vary the mutation rate. What is the trade-off between exploration and convergence?

**You've succeeded when** you can say what each change did to the learning curve, not just that it changed.

<details><summary>Speaker notes</summary>

I do not want a favorite. Each method trades a piece of knowledge for a piece of effort, and the table is the summary. The exercises are for the week, and the notebooks have everything you need.

</details>

## Reflection

Take five minutes and write one sentence for each of these.

- **Personal.** What idea from today changed how you think about a reward you rely on every day?
- **Technical.** What is one question you still have about value iteration or Q-learning?
- **Societal.** Who benefits and who is affected by a system that learns from rewards?

**Do:** Post your three sentences in the team chat before you leave.

<details><summary>Speaker notes</summary>

Collect the personal line informally. The point is that the technical work connects to a system they already use and to a decision that lands on someone else.

</details>
