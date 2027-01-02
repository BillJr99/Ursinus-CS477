---
layout: textbook
permalink: /Tutorials/GeneticAlgorithms
title: "CS477: Genetic Algorithms, from Hill Climbing to Permutation Crossover and DEAP"

info:
  coursenum: CS477
  eyebrow: "Tutorial"
  numbering: false
  objectives:
    - "Traced hill climbing on a one-dimensional landscape and named the local maximum it reaches"
    - "Worked one genetic-algorithm generation by hand: fitness, roulette selection, crossover and mutation"
    - "Worked PMX and OX by hand on a five-city tour and checked that both children are valid permutations"
    - "Replaced the hand-rolled loop with DEAP and compared the two"

tags:
  - optimization
  - evolutionary-computation
  - assignment-companion
---

## Learning Goals

By the end of this page you can trace hill climbing, work one GA generation by hand, apply PMX and OX to a tour,
and write the same loop with DEAP. The class deck argues when a GA is the right tool; this page works the steps.

## Hill climbing on a one-dimensional landscape

Let $$f(x) = -(x-5)^2 + 20$$, plus a bump of $$+6$$ at $$x = 2$$. Neighbors are $$x-1$$ and $$x+1$$. Start at
$$x = 0$$:

| $$x$$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| $$f(x)$$ | -5 | 4 | 17 | 16 | 19 | 20 |

From $$0$$, the neighbor $$1$$ is better, so move. From $$1$$, the neighbor $$2$$ is better, so move. From $$2$$,
neither neighbor is strictly better ($$4$$ and $$16$$ against $$17$$), so the climber stops at **2**, a strict local
maximum. The global maximum is at $$5$$. The bump at $$2$$ is exactly the trap: a small plus on a slope can hold
the climber. The class deck lists the remedies (random restarts, sideways moves, first-choice, simulated
annealing).

## One generation by hand

Maximize the number of 1s in a 4-bit string (OneMax). Four individuals:

| # | chromosome | fitness | roulette share |
|---|---|---|---|
| 1 | `0111` | 3 | $$3/8 = 0.375$$ |
| 2 | `1101` | 3 | $$3/8 = 0.375$$ |
| 3 | `0010` | 1 | $$1/8 = 0.125$$ |
| 4 | `1000` | 1 | $$1/8 = 0.125$$ |

Suppose the wheel selects individuals 1 and 2. Cut after bit 2:

- `01|11` and `11|01`
- Child A = `01` + `01` = `0101` (fitness 2)
- Child B = `11` + `11` = `1111` (fitness 4)

Child B joins the prefix `11` of parent 2 with the suffix `11` of parent 1, so it is better than either parent. Now
mutate child B with a single bit flip, say the last bit: `1110` (fitness 3). Real GAs repeat this for many
generations with a population, selection pressure and elitism.

## Permutations: PMX and OX by hand

A tour is a permutation of the cities $$1, \dots, 5$$. Plain one-point crossover breaks the permutation, so we use
an order-preserving operator. Parents:

$$A = [1, 2, 3, 4, 5], \qquad B = [3, 5, 4, 2, 1]$$

Cut positions 2 to 4 (1-indexed). **PMX** copies the segment and resolves conflicts through the segment mapping
($$2 \leftrightarrow 5$$, $$3 \leftrightarrow 4$$, $$4 \leftrightarrow 2$$):

- Child 1 = `[5, 2, 3, 4, 1]`
- Child 2 = `[1, 5, 4, 2, 3]`

**OX** copies the segment and fills the remaining positions in the other parent's order, skipping the segment,
starting after the second cut and wrapping round:

- Child 1 = `[5, 2, 3, 4, 1]`
- Child 2 = `[3, 5, 4, 2, 1]`

Both children are valid permutations. PMX and OX agree on child 1 here and differ on child 2, which is normal:
they preserve different information about the parents.

## The same loop in DEAP

DEAP removes the boilerplate. The individual is a list, the fitness is a tuple, and the operators are registered:

```python
import random
from deap import base, creator, tools, algorithms

random.seed(0)

creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMax)

toolbox = base.Toolbox()
toolbox.register("attr_bool", random.randint, 0, 1)
toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_bool, n=20)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

def evalOneMax(individual):
    return (sum(individual),)

toolbox.register("evaluate", evalOneMax)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutFlipBit, indpb=0.05)
toolbox.register("select", tools.selTournament, tournsize=3)

pop = toolbox.population(n=50)
pop, log = algorithms.eaSimple(pop, toolbox, cxpb=0.7, mutpb=0.2, ngen=40, verbose=False)
best = tools.selBest(pop, k=1)[0]
print("best fitness:", sum(best))
```

Output (with `deap` installed):

```
best fitness: 20
```

The [genetic-algorithm notebook](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/GeneticAlgorithm_FromScratch_ToyExample.ipynb)
runs the from-scratch version on the same OneMax idea, and the
[hill-climbing notebook](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/HillClimbing_Pacman_From_Scratch.ipynb)
runs the local-search half.

## You've succeeded when

- You can say why the climber stops at 2 and what the global maximum is.
- You can compute the two PMX children and the two OX children for the five-city example.
- You can explain what DEAP's `mate`, `mutate` and `select` registrations replace.

## Try this

- Change the bump in the landscape from $$+6$$ at $$x=2$$ to $$+25$$ and see where the climber stops.
- Run PMX and OX on the same parents with a different cut point and check both children are still permutations.

## Links

- [Optimization and Genetic Algorithms class deck]({{ site.lia_viewer_url }}{{ site.raw_pages_url }}Activities/liascript-optimizationga.md).
- [Genetic algorithm notebook](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/GeneticAlgorithm_FromScratch_ToyExample.ipynb).
- [Assignment: Optimization with Genetic Algorithms]({{ site.baseurl }}/Assignments/GeneticAlgorithm): Stage 2 is the
  from-scratch loop, Stage 3a is DEAP, Stage 3b is the TSP with PMX or OX.
