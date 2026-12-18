# Optimization and Local Search: From Hill Climbing to Genetic Algorithms
<!--
author:   William M. Mongan
language: en
narrator: US English Male
comment:  Render via https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-optimizationga.md
import:   https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md
link:     https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-5
           https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap
-->

# Optimization and Local Search: From Hill Climbing to Genetic Algorithms

Last week we searched for a **path**. This week we search for a **thing**: the best schedule, the best circuit layout, the best set of knapsack items. When only the final answer matters, we can drop the path and use **local search**. When the landscape is treacherous, we can evolve solutions with a **genetic algorithm (GA)**.

**By the end of today you can:**

- Explain how hill climbing fails and name three traps
- Describe a GA's loop and what selection, crossover and mutation each do
- Run one GA generation by hand
- Tune a GA's mutation rate and explain what you see
- Say when a GA is the right tool, and when it is not

<details><summary>Speaker notes</summary>

Last week the route mattered. Today only the final configuration matters, so we stop remembering how we got there. That saves memory and opens a new family of methods.

</details>

## Notebooks

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/HillClimbing_Pacman_From_Scratch.ipynb) Hill climbing (Pacman, from scratch)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/GeneticAlgorithm_FromScratch_ToyExample.ipynb) Genetic algorithm (from scratch)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-geneticalgorithm-fromscratch-toyexample-1): [cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-geneticalgorithm-fromscratch-toyexample-1) [cell 5](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-geneticalgorithm-fromscratch-toyexample-5) [cell 6](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-geneticalgorithm-fromscratch-toyexample-6) [cell 7](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-geneticalgorithm-fromscratch-toyexample-7) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-geneticalgorithm-fromscratch-toyexample-8) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-geneticalgorithm-fromscratch-toyexample-9) [cell 10](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-geneticalgorithm-fromscratch-toyexample-10) <!-- code-viz link -->

**Do:** Open both notebooks now. We come back to them after the hand example.

<details><summary>Speaker notes</summary>

We will not run them until we have done a generation by hand, because the code makes more sense after you have seen the steps.

</details>

## Hill Climbing: Fog on the Mountain

You are on a foggy mountainside. You cannot see the summit, only the slope under your feet. A reasonable plan is to **always step uphill**. Three things go wrong:

- A **local maximum**: a small hill that is not the mountain.
- A **plateau**: every direction feels flat.
- A **ridge**: every single step goes down, even though a diagonal pair of steps goes up.

**Discuss:** Which trap is hardest to notice while you are standing in it?

<details><summary>Speaker notes</summary>

The local maximum is the sneaky one, because from where you stand it looks exactly like the top. Every fix we study is a way out of these traps: random restarts, simulated annealing's willingness to go downhill, and the population of a GA.

</details>

## The Optimization Problem

We want

$$
x^* = \arg\max_{x \in \mathcal{X}} f(x)
$$

where $\mathcal{X}$ is a huge space of **candidate solutions** and $f$ is the **objective**, also called **fitness**. Local search keeps one *current* candidate and moves among its **neighbors** $N(x)$. It needs only $O(1)$ memory.

Hill climbing in four steps:

1. Start at some $x$, often random.
2. Look at the neighbors $N(x)$ and their scores.
3. If a neighbor $x'$ has $f(x') > f(x)$, move there and repeat.
4. Otherwise stop. You are at a **local optimum**, and there is no promise it is global.

**Do:** Pick a neighbor rule for the knapsack problem, such as "flip one item in or out." How many neighbors does a 10-item knapsack have?

<details><summary>Speaker notes</summary>

Ten items gives 10 neighbors. The neighbor rule is your design choice, and it decides how the landscape looks. Simulated annealing and other variants come back in the Heuristic Search module.

</details>

## Genetic Algorithms: Evolution as Search

A GA keeps a **population** of candidates, not just one, and improves it with operators borrowed from biology.

| Biology | GA operator | What it does for search |
|---|---|---|
| Chromosome | **Encoding** (such as a bit string) | Represents one candidate |
| Survival of the fittest | **Selection** | Focuses effort on promising candidates |
| Reproduction | **Crossover** | Combines parts of two good solutions |
| Mutation | **Mutation** | Randomly flips pieces, which keeps diversity |
| Generations | **Replacement and elitism** | Repeats; elitism never loses the best |

**Discuss:** Which operator makes big jumps, and which makes small local changes?

<details><summary>Speaker notes</summary>

Crossover makes the big jumps. Mutation makes small local changes, and it is the only way to bring back a bit value that has vanished from the whole population. Selection pushes toward the good, and mutation pushes toward the new. Hold on to that tension.

</details>

## The GA Loop

1. **Initialize** a random population of $P$ individuals.
2. **Evaluate** each individual's fitness $f$.
3. **Select** parents, favoring higher fitness (roulette wheel or tournament).
4. **Cross over** pairs of parents to make children.
5. **Mutate** each child, with a small probability per gene.
6. **Replace** the old population, optionally keeping the elite, and go to step 2.

**Do:** On a sticky note, write which step uses randomness. (There is more than one.)

<details><summary>Speaker notes</summary>

Randomness appears in four places: the initial population, the selection draw, the crossover cut point, and mutation. That is why we report averages over many seeds.

</details>

## One Generation by Hand

**Problem:** maximize $f(x) = x^2$ for integers $x \in [0, 31]$. Encode $x$ in 5 bits. The population has 4 individuals.

| # | Chromosome | $x$ | $f(x)=x^2$ | Share of total |
|---|---|---|---|---|
| 1 | `01101` | 13 | 169 | $169/1170 \approx 0.14$ |
| 2 | `11000` | 24 | 576 | $576/1170 \approx 0.49$ |
| 3 | `01000` | 8  | 64  | $64/1170 \approx 0.06$ |
| 4 | `10011` | 19 | 361 | $361/1170 \approx 0.31$ |

The total fitness is $169 + 576 + 64 + 361 = 1170$. For **roulette-wheel selection**, spin a wheel whose slices are the shares above.

**Discuss:** Which individual will probably be drawn most? Can individual 3 still be drawn?

<details><summary>Speaker notes</summary>

Individual 2 owns 49 percent of the wheel, so it will usually be drawn about twice in four spins. Individual 3 owns 6 percent, so it will often vanish, but not always. Nothing is certain, and that randomness preserves diversity. Suppose we draw parents 1 and 2, and parents 2 and 4.

</details>

## Crossover and Mutation by Hand

**Crossover.** Take parents `0110|1` and `1100|0` with a cut after bit 4:

- Child A = `0110` + `0` = `01100` ($x=12$)
- Child B = `1100` + `1` = `11001` ($x=25$, fitness $625$)

**Mutation.** Flip each bit with probability $p_m = 0.01$. If child B's third bit flips, it becomes `11101` ($x=29$, fitness $841$).

**Do:** Cross over parents 2 and 4 (`11000` and `10011`) with a cut after bit 2. What are the two children and their fitness?

<details><summary>Speaker notes</summary>

Child B beat both of its parents, 625 against 169 and 576. That is the magic of crossover: it joins the high-order bits of one parent to the low-order bits of the other. Short high-fitness patterns, called building blocks, tend to spread. For the Do, the children are `11011` (x equals 27, fitness 729) and `10000` (x equals 16, fitness 256). After a few generations the population heads toward `11111`, which is 31, fitness 961.

</details>

## A Tiny GA in Code

<!-- run: id=cs477-liascript-optimizationga-1 viz=env -->
```python
import random
random.seed(477)

TARGET_LEN = 20                      # maximize number of 1s ("OneMax")
POP, GENS, P_MUT = 30, 40, 0.02

def fitness(ind):        return sum(ind)
def random_ind():        return [random.randint(0, 1) for _ in range(TARGET_LEN)]

def tournament(pop, k=3):
    return max(random.sample(pop, k), key=fitness)

def crossover(a, b):
    cut = random.randrange(1, TARGET_LEN)
    return a[:cut] + b[cut:]

def mutate(ind):
    return [1 - g if random.random() < P_MUT else g for g in ind]

pop = [random_ind() for _ in range(POP)]
for gen in range(GENS):
    best = max(pop, key=fitness)
    if gen % 10 == 0:
        print(f"gen {gen:3d}  best fitness = {fitness(best)}/{TARGET_LEN}")
    elite = [best]                                   # elitism: keep the champion
    pop = elite + [mutate(crossover(tournament(pop), tournament(pop)))
                   for _ in range(POP - 1)]
print("final best:", max(pop, key=fitness), "fitness", fitness(max(pop, key=fitness)))
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-optimizationga-1) <!-- code-viz link -->

**Discuss:** Predict how fast the best fitness reaches 20 out of 20.

**Do:** Run it. Then set `P_MUT` to 0.2 and run it again.

<details><summary>Speaker notes</summary>

With these settings the run reaches 20 out of 20 within 10 generations. That is quick, because this problem, called OneMax, is easy. Selection and crossover do the early work. With `P_MUT` at 0.2, the best fitness stalls near 18, because mutation destroys good solutions faster than selection can keep them. That is the exploration and exploitation tension in one number. Now run the GA notebook and read its visualization.

</details>

## Design Choices That Make or Break a GA

1. **Encoding.** Bit strings fit knapsack problems, permutations fit routing and scheduling (with order-preserving crossover), and real vectors fit parameter tuning.
2. **Fitness shaping.** For constrained problems, subtract a **penalty** for violations instead of discarding infeasible children.
3. **Selection pressure.** A bigger tournament size $k$ converges faster, but risks **premature convergence** to a mediocre answer.
4. **Diversity.** A higher mutation rate, fresh random individuals or fitness sharing keep the population from collapsing into clones.
5. **Statistics.** Report the mean over several seeds, never one lucky run. You will do this in the GA assignment.

**Discuss:** Your GA's population is nearly identical after 5 generations. Which choice above do you change first?

<details><summary>Speaker notes</summary>

Raise mutation or inject random individuals. A population of clones has stopped exploring, so crossover just recombines copies of the same thing.

</details>

## When to Reach for a GA

Use a GA when:

- The objective is a **black box** with no gradients, the landscape is rugged, or the candidates are discrete structures.
- You can afford many fitness evaluations and want *good* answers, not provably optimal ones.

Use something else when:

- The problem is smooth and differentiable. **Gradient descent**, coming in the regression module, is far more efficient.
- A classical exact algorithm exists. Use UCS or A* for shortest paths.

GAs return later as an alternative to reinforcement learning for policy search.

**Do:** Name one problem from your own work that suits a GA and one that does not.

<details><summary>Speaker notes</summary>

A GA is a flexible tool, not a first resort. If you can compute a gradient or run an exact algorithm, do that.

</details>

## Check Your Understanding

[[MC]]
In the worked example, crossover of `01101` and `11000` produced `11001` with fitness 625, exceeding both parents (169, 576). Which GA principle does this illustrate?
- ( ) Mutation reintroduces lost genetic material.
- (x) Crossover can combine complementary building blocks from two parents.
- ( ) Elitism guarantees monotone improvement.
- ( ) Roulette-wheel selection is unbiased.

[[MC]]
Your GA's population becomes nearly identical after 5 generations and stops improving, far from the optimum. Which change is *most* directly aimed at this failure?
- ( ) Decrease the mutation rate to zero.
- ( ) Increase tournament size from 3 to 10.
- (x) Increase the mutation rate or inject random individuals to restore diversity.
- ( ) Remove elitism so the best individual can be lost.

**Discuss:** Optimization is never neutral: a GA maximizes exactly the fitness function you write. Suppose you evolve staff schedules with fitness equal to "labor cost minimized." What stakeholder concerns does that objective silently ignore, and how would you encode them?

<details><summary>Speaker notes</summary>

Take the quiz first, then the discussion. The staff schedule question is the important one: the GA will find exactly what you ask for. If you forget fairness, rest days or preferences, the GA will happily violate them. Encoding a concern means adding it to the fitness, often as a penalty.

</details>
