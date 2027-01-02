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

## How Today Runs

| Part | What your team does |
|---|---|
| Hill climbing | Run the climber and name where it stops |
| The GA loop | Label the five steps in order |
| One generation by hand | Build four children from the parents |
| Crossover and mutation | Say what each operator adds |
| A tiny GA | Run the code and read the fitness curve |

**Do:** Move to your team and rotate roles (Manager, Recorder, Presenter, Reflector). The Recorder keeps the team's list of the design choices that matter.

<details><summary>Speaker notes</summary>

The plan is the shape of the meeting, not a minute-by-minute script. Let a team that is productive stay on a part a little longer.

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

Give people a minute and take a few votes before saying anything. Ask each voter what they would see or feel while standing there. Then tie the traps to the fixes we study: random restarts, simulated annealing's willingness to go downhill, and the population of a GA.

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

Let students count on paper first. Listen for people who count pairs or subsets instead of single flips, and ask them what rule they used. Stress that the neighbor rule is a design choice that decides how the landscape looks. Simulated annealing and other variants come back in the Heuristic Search module.

</details>

---

**Day 1 ends here.** You have local search and the landscape picture. Day 2 opens the population approach, the genetic algorithm.

---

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

Ask for answers in pairs, then ask each pair to justify one operator. Push on the word "jump": how far does a child land from its parents? Ask what happens to a bit value that no one in the population carries. Hold on to the tension between selection and mutation for later slides.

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

Collect sticky notes and compare. Ask who found more than one step, and have them point to the step. Connect the count to why we report averages over many seeds.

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

Have students vote on both questions before you discuss them. Listen for the idea that a low share is a small chance, not zero. Ask how this differs from always keeping the top two. Then announce the spins for the next slide: parents 1 and 2, and parents 2 and 4.

</details>

## Crossover and Mutation by Hand

**Crossover.** Take parents `0110|1` and `1100|0` with a cut after bit 4:

- Child A = `0110` + `0` = `01100` ($x=12$)
- Child B = `1100` + `1` = `11001` ($x=25$, fitness $625$)

**Mutation.** Flip each bit with probability $p_m = 0.01$. If child B's third bit flips, it becomes `11101` ($x=29$, fitness $841$).

**Do:** Cross over parents 2 and 4 (`11000` and `10011`) with a cut after bit 2. What are the two children and their fitness?

<details><summary>Speaker notes</summary>

Point out that child B scores higher than both of its parents, then ask why. Let students do the Do on paper and check each other's children, then ask for the fitness values. Watch for the cut placed after the wrong bit, and for students who forget to convert the children to x before squaring. Ask what the best possible chromosome is and whether crossover alone can reach it. Mention that short high-fitness patterns, called building blocks, tend to spread.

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

Collect written predictions before anyone runs the code. After the first run, compare predictions with the printed generations and ask what made the problem easy. Have students record what the second run does, and ask them to explain the difference in terms of exploration and exploitation. Then move to the GA notebook and read its visualization.

</details>

## Design Choices That Make or Break a GA

1. **Encoding.** Bit strings fit knapsack problems, permutations fit routing and scheduling (with order-preserving crossover), and real vectors fit parameter tuning.
2. **Fitness shaping.** For constrained problems, subtract a **penalty** for violations instead of discarding infeasible children.
3. **Selection pressure.** A bigger tournament size $k$ converges faster, but risks **premature convergence** to a mediocre answer.
4. **Diversity.** A higher mutation rate, fresh random individuals or fitness sharing keep the population from collapsing into clones.
5. **Statistics.** Report the mean over several seeds, never one lucky run. You will do this in the GA assignment.

**Discuss:** Your GA's population is nearly identical after 5 generations. Which choice above do you change first?

<details><summary>Speaker notes</summary>

Have students pick one choice and defend it to a neighbor. Ask what crossover does when both parents are the same. Watch for the answer "larger tournament", and ask what that does to selection pressure.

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

**You've succeeded when** your two examples differ on whether the answer is a configuration you can encode.

<details><summary>Speaker notes</summary>

A GA is a flexible tool, not a first resort. If you can compute a gradient or run an exact algorithm, do that.

</details>

## Check Your Understanding

In the worked example, crossover of `01101` and `11000` produced `11001` with fitness 625, exceeding both parents (169, 576). Which GA principle does this illustrate?

[( )] Mutation reintroduces lost genetic material.
[(X)] Crossover can combine complementary building blocks from two parents.
[( )] Elitism guarantees monotone improvement.
[( )] Roulette-wheel selection is unbiased.

Your GA's population becomes nearly identical after 5 generations and stops improving, far from the optimum. Which change is *most* directly aimed at this failure?

[( )] Decrease the mutation rate to zero.
[( )] Increase tournament size from 3 to 10.
[(X)] Increase the mutation rate or inject random individuals to restore diversity.
[( )] Remove elitism so the best individual can be lost.

**Discuss:** Optimization is never neutral: a GA maximizes exactly the fitness function you write. Suppose you evolve staff schedules with fitness equal to "labor cost minimized." What stakeholder concerns does that objective silently ignore, and how would you encode them?

<details><summary>Speaker notes</summary>

Take the quiz first, then the discussion. Give the staff schedule question the most time. Ask students to name stakeholders (staff, managers, customers) and what each would want. Then ask where each concern would go in the algorithm. Link back to the fitness shaping slide.

</details>

## Reflection

Take five minutes and write one sentence for each of these.

- **Personal.** What idea from today changed how you think about an optimization you use every day?
- **Technical.** What is one question you still have about crossover and selection?
- **Societal.** Who benefits and who is affected when an optimizer chooses a schedule or a route for people?

**Do:** Post your three sentences in the team chat before you leave.

<details><summary>Speaker notes</summary>

Collect the personal line informally. The point is that the technical work connects to a system they already use and to a decision that lands on someone else.

</details>
