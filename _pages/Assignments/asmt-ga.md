---
layout: assignment
permalink: Assignments/GeneticAlgorithm
title: "Assignment: Optimization with Genetic Algorithms (GA) - From Scratch and with Libraries"

info:
  points: 100
  goals:
    - Build intuition for stochastic search and evolutionary optimization.
    - Implement a Genetic Algorithm (GA) from scratch for a meaningful toy problem.
    - Compare your implementation with a reference library (e.g., DEAP) on the same task.
    - Analyze convergence, hyperparameters, and solution quality.
  purpose: "In this assignment you build a genetic algorithm from scratch, check it against DEAP, and study how its settings change convergence. You also reflect on the design choices and ethics of optimization."
  concepts:
    - Representation (encoding) and fitness functions
    - Selection (roulette, tournament), crossover, mutation, elitism
    - Premature convergence and diversity maintenance
    - Constraint handling and penalty methods
    - Statistical comparison across runs (random seeds)
  tasks:
    - Implement a GA from scratch on a constrained knapsack-style problem.
    - Instrument and visualize fitness over generations.
    - Re-solve with a GA library (DEAP) and compare performance.
    - Conduct sensitivity analysis over population size, mutation rate, and selection scheme.
  first_draft:
    description: "A short first draft, scored 1 to 3 in each category. Submit it by its due date and use the feedback in your final draft."
    rubric:
      - description: "Stages 1 and 2 working"
        one: "The instance or the GA operators do not run yet."
        two: "The fitness function and some operators run, but the loop does not finish."
        three: "Instance, fitness, operators and the GA loop run, and a best and mean fitness plot is shown."
      - description: "Plan for DEAP, TSP and ablations"
        one: "No plan for the remaining stages."
        two: "A plan names the remaining stages but not which ablations or how you will compare to DEAP."
        three: "A plan names the DEAP comparison, the TSP crossover you will use, and at least two ablations."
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
    - weight: 6
      description: "Stage 1: knapsack instance and penalized fitness"
      preemerging: "The 40 item instance or the penalized fitness function is incomplete or does not run."
      beginning: "Both run, but fitness is wrong on a small case you checked by hand, or the answer is hardcoded."
      progressing: "Both run and fitness matches a hand-checked small case, with one small defect or the lambda = 0 checkpoint explained only partly."
      proficient: "Both run, fitness matches a hand-checked small case, the lambda = 0 checkpoint is explained, and your submission shows how you checked."
    - weight: 9
      description: "Stage 2.1 and 2.2: representation, selection, crossover, mutation and elitism"
      preemerging: "The binary encoding, tournament selection, one-point crossover, bit-flip mutation or elitism is incomplete or does not run."
      beginning: "They run, but a small test of an operator fails (child length is not n, elites do not survive), or the answer is hardcoded."
      progressing: "They run and each operator passes a small test, with one small defect or missing test."
      proficient: "They run, each operator passes a small test (lengths stay n, elites survive), and your submission shows the tests."
    - weight: 8
      description: "Stage 2.3: GA loop with best and mean fitness plot and a feasible best solution"
      preemerging: "The best and mean fitness plot is missing, or has no axis labels or legend."
      beginning: "The plot is labeled, but it does not show convergence, or the best solution's weight, capacity and value are not reported."
      progressing: "The plot is labeled, shows convergence, and reports the best solution's weight, capacity and value, with one unclear part."
      proficient: "The plot is labeled, shows convergence, reports the best solution's weight, capacity and value, and your discussion refers to it."
    - weight: 8
      description: "Stage 3a: DEAP re-solve and comparison with your GA"
      preemerging: "A sentence or two compares your GA and DEAP, with no evidence from your own results."
      beginning: "The comparison describes the curves, but ties no plot, table or number to it."
      progressing: "The comparison cites numbers or plots for both curves and the final fitness, and gives a hypothesis for any difference."
      proficient: "The comparison cites numbers or plots, explains the cause of any difference, and says what you would test next."
    - weight: 5
      description: "Stage 3b: TSP cities, distance matrix and permutation initialization"
      preemerging: "The 30 city instance, distance matrix, tour_length or random permutation initialization is incomplete or does not run."
      beginning: "They run, but tour_length is wrong on the identity order or a nearest-neighbor order, or the answer is hardcoded."
      progressing: "They run and tour_length is right on both orders, with one small defect or missing check."
      proficient: "They run, tour_length is right on the identity order and a nearest-neighbor order, and your submission shows the check."
    - weight: 8
      description: "Stage 3b: permutation-safe crossover (PMX or OX) and at least one permutation mutation"
      preemerging: "Your crossover or mutation is incomplete or does not run."
      beginning: "They run, but some children have duplicate or missing cities, or the answer is hardcoded."
      progressing: "They run and every child is a valid permutation, with one small defect or missing check."
      proficient: "They run, every child is a valid permutation with no duplicates or missing cities, and your submission shows the check."
    - weight: 8
      description: "Stage 3b: TSP GA loop, tour plot, nearest-neighbor baseline and reporting prompts"
      preemerging: "A sentence or two on the TSP results, with no evidence from your own run."
      beginning: "The tour plot and best length are shown, but the nearest-neighbor baseline or the effect of p_c, p_m and elitism is missing or has no numbers."
      progressing: "The tour plot, best length and baseline are shown, and the effect of p_c, p_m and elitism is discussed with numbers, with one gap."
      proficient: "The tour plot, best length and baseline are shown, the effect of p_c, p_m and elitism is discussed with numbers, the cause is explained, and you say what you would test next."
    - weight: 8
      description: "Stage 4: at least two ablations with plots"
      preemerging: "The ablation plots (best and mean fitness per generation for each setting) are missing, or have no axis labels or legend."
      beginning: "The plots are labeled, but they cover fewer than two of the five parameters or leave out settings from the list."
      progressing: "The plots are labeled and cover at least two parameters with every listed setting, with one unclear part."
      proficient: "The plots are labeled, cover at least two parameters with every listed setting, and your discussion refers to them."
    - weight: 4
      description: "Stage 4: discussion of diversity, convergence speed, solution quality and premature convergence"
      preemerging: "A sentence or two, with no evidence from your own results."
      beginning: "The discussion describes your results but ties no plot, table or number to them."
      progressing: "The discussion cites numbers or plots and explains the cause."
      proficient: "The discussion cites numbers or plots, explains the cause, and says what you would change or test next."
    - weight: 4
      description: "Stage 5: ethics and responsible optimization reflection"
      preemerging: "A sentence or two on penalty design, fairness and reproducibility, with no link to your own work."
      beginning: "The paragraph covers the topics in general, but not your own penalty, seeds or settings."
      progressing: "The paragraph covers penalty design, fairness and reproducibility, with specifics from your run for most of them."
      proficient: "The paragraph covers penalty design, fairness and reproducibility, each tied to a choice you made, and says what you would change."
    - weight: 5
      description: "Submitted on time"
      preemerging: "Not submitted before it closes, 10 days after the due date."
      beginning: "Submitted two or more days late, before it closes. The 10% per day late penalty also applies."
      progressing: "Submitted up to one day late. The 10% late penalty also applies."
      proficient: "Submitted on or before the due date and time."
    - weight: 3
      description: "Submission logistics"
      preemerging: "Submitted in the wrong place or format, or split across several submissions, so the grader has to ask for it."
      beginning: "Submitted in the right place, but with the wrong file type, more than one submission, or links that do not open."
      progressing: "Submitted once in the right place with the right file types, with one broken link or stray file."
      proficient: "One ZIP on Canvas, correct file types, and every link opens."
    - weight: 4
      description: "Documented"
      preemerging: "Almost no comments or notes, and a reader cannot tell how to run your work."
      beginning: "Some comments or notes, but a reader cannot tell what each stage does or how to run it."
      progressing: "Each function has a docstring or comment, each stage has a markdown note, and seeds, hyperparameters and library versions are listed, with one gap."
      proficient: "Each function has a docstring or comment, each stage has a markdown note, seeds, hyperparameters and library versions are listed, and a reader can run it from your notes alone."
    - weight: 3
      description: "All required files included"
      preemerging: "More than half of the items in What to Turn In are missing."
      beginning: "One or two required items are missing, empty, or will not open."
      progressing: "Every required item is present and opens, but one is incomplete."
      proficient: "Every item in What to Turn In is present, opens, and is complete: the notebook or scripts (from-scratch GA and DEAP), the plots, the 2 to 3 page report, and the final best solution with its feasibility check."
    - weight: 3
      description: "Nothing extraneous"
      preemerging: "The submission includes build output, a virtual environment, large data files, a secret, or several old copies."
      beginning: "The submission includes several stray items (.DS_Store, __pycache__, .ipynb_checkpoints, duplicate or old versions)."
      progressing: "One or two stray files that do not affect the work."
      proficient: "Only the required items: no checkpoints, caches, virtual environments, data dumps, old copies or secrets."
    - weight: 3
      description: "Well organized"
      preemerging: "The notebook or files are in no clear order, or cells fail when run top to bottom."
      beginning: "Some structure, but the order is hard to follow or the layout changes from section to section."
      progressing: "A clear structure with one inconsistency."
      proficient: "The notebook follows the stage order with a heading per stage, runs top to bottom without edits, and formatting is consistent."
    - weight: 3
      description: "Properly named"
      preemerging: "Files and code have default or unclear names (Untitled.ipynb, final2.py, x1), and the function names the assignment gives are not used."
      beginning: "Some names are clear or follow the assignment, but others are generic, or the naming style is inconsistent."
      progressing: "The function names the assignment gives are used (fitness, init_individual, tournament_select, one_point_crossover, bit_flip_mutation, elitism, run_ga, pmx_crossover or ordered_crossover, swap_mutation), and other names are clear and consistent, with one exception."
      proficient: "The function names the assignment gives are used (fitness, init_individual, tournament_select, one_point_crossover, bit_flip_mutation, elitism, run_ga, pmx_crossover or ordered_crossover, swap_mutation), and other names are clear and use one convention throughout."
    - weight: 8
      description: "Use of first draft feedback"
      preemerging: "No sign that the first-draft feedback was read, and the revision does not mention it."
      beginning: "The feedback is mentioned, but the revision changes little."
      progressing: "The revision changes things in response to the feedback, and a short note says what changed and why."
      proficient: "The revision responds to the feedback throughout, and a short reflection says what changed, what did not, and why."
tags:
  - ai
  - optimization
  - evolutionary-computation
---

## What to Do

You build a genetic algorithm (GA) for the knapsack problem, check it against DEAP, extend it to the traveling salesman problem (TSP), and study how its settings matter. Work in one notebook, one section per stage. Fix the random seeds and note your library versions so a reader can rerun it. The [Genetic Algorithms tutorial]({{ site.baseurl }}/Tutorials/GeneticAlgorithms) works hill climbing, one generation, PMX and OX, and DEAP.

Knapsack: choose items with values $$v_i$$ and weights $$w_i$$ to maximize total value within capacity $$W$$. The decision vector is $$x \in \{0,1\}^n$$. We allow overweight solutions but penalize them:

$$
\max_{x \in \{0,1\}^n} \; f(x) = \sum_{i=1}^n v_i x_i - \lambda \max\!\left(0, \sum_{i=1}^n w_i x_i - W \right).
$$

### Stage 0: Set up

Use Python 3.9 or later. DEAP is needed only for Stage 3a and the optional DEAP TSP step. If you cannot install it, finish everything else and say so in your notebook.

```python
import numpy as np
import matplotlib.pyplot as plt
rng = np.random.default_rng(42)

# Optional (library portion)
try:
    import deap
    from deap import base, creator, tools, algorithms
    HAS_DEAP = True
except Exception as e:
    HAS_DEAP = False
    print("DEAP not available; you can still complete the from-scratch portion.")
```

### Stage 1: Build the instance and the fitness

1. Make a 40 item instance. Weights and values are positive integers, and the capacity $$W$$ decides what is feasible.
2. Write `fitness(x)`. It uses a penalty $$\lambda$$ for weight over capacity.
3. Test `fitness` on a tiny case you can work out by hand.

```python
n = 40
values  = rng.integers(10, 100, size=n)
weights = rng.integers(5, 40, size=n)
W = int(0.3 * weights.sum())  # capacity
lam = 10.0                    # penalty coefficient

def fitness(x):
    x = np.asarray(x, dtype=int)
    total_v = (values * x).sum()
    overflow = max(0, (weights * x).sum() - W)
    return total_v - lam * overflow
```

**Checkpoint:** What happens to the best solutions if you set $$\lambda = 0$$? Explain why a positive penalty is needed.

### Stage 2: Write the GA

1. Use a binary vector of length $$n$$ as the representation.

```python
def init_individual(n, p_one=0.3):
    return (rng.random(n) < p_one).astype(int)

def init_population(pop_size, n):
    return [init_individual(n) for _ in range(pop_size)]
```

{:start="2"}
2. Add tournament selection, one-point crossover, bit-flip mutation and elitism (the top $$k$$ of the old population survive). Test each operator on a small case: children keep length $$n$$, and elites survive.

```python
def tournament_select(pop, k=3):
    i = rng.integers(0, len(pop), size=k)
    cand = [pop[j] for j in i]
    fit = [fitness(c) for c in cand]
    return cand[int(np.argmax(fit))].copy()

def one_point_crossover(a, b, p_c=0.9):
    if rng.random() >= p_c or len(a) < 2:
        return a.copy(), b.copy()
    cx = rng.integers(1, len(a))
    c1 = np.concatenate([a[:cx], b[cx:]])
    c2 = np.concatenate([b[:cx], a[cx:]])
    return c1, c2

def bit_flip_mutation(x, p_m=0.01):
    mask = rng.random(len(x)) < p_m
    y = x.copy()
    y[mask] = 1 - y[mask]
    return y

def elitism(pop, new_pop, k=2):
    elite_idx = np.argsort([-fitness(ind) for ind in pop])[:k]
    elites = [pop[i].copy() for i in elite_idx]
    # Replace worst k in new_pop with elites
    worst_idx = np.argsort([fitness(ind) for ind in new_pop])[:k]
    for idx, e in zip(worst_idx, elites):
        new_pop[idx] = e
    return new_pop
```

{:start="3"}
3. Write the main loop, record best and mean fitness each generation, and plot them. Report the best solution's total weight, capacity and total value.

```python
def run_ga(pop_size=80, generations=150, p_c=0.9, p_m=0.01, k_tourn=3, elite_k=2, seed=42):
    global rng
    rng = np.random.default_rng(seed)
    pop = init_population(pop_size, n)
    best_hist, mean_hist = [], []
    for g in range(generations):
        fitnesses = np.array([fitness(ind) for ind in pop])
        best_hist.append(fitnesses.max())
        mean_hist.append(fitnesses.mean())

        # Mating
        new_pop = []
        while len(new_pop) < pop_size:
            p1, p2 = tournament_select(pop, k_tourn), tournament_select(pop, k_tourn)
            c1, c2 = one_point_crossover(p1, p2, p_c=p_c)
            c1, c2 = bit_flip_mutation(c1, p_m=p_m), bit_flip_mutation(c2, p_m=p_m)
            new_pop.extend([c1, c2])
        new_pop = new_pop[:pop_size]
        pop = elitism(pop, new_pop, k=elite_k)

    # Final eval
    fitnesses = np.array([fitness(ind) for ind in pop])
    best = pop[int(np.argmax(fitnesses))]
    return best, best_hist, mean_hist

best, best_hist, mean_hist = run_ga()
plt.plot(best_hist, label="Best")
plt.plot(mean_hist, label="Mean")
plt.xlabel("Generation"); plt.ylabel("Fitness"); plt.legend(); plt.show()

print("Best fitness:", fitness(best))
print("Weight used:", (weights*best).sum(), "/ capacity", W)
```

**Checkpoint:** Is your best solution feasible, $$\sum_i w_i x_i \le W$$? What is its total value $$\sum_i v_i x_i$$?

### Stage 3a: Check against DEAP

Re-solve the same instance with DEAP, and compare the two sets of curves and the final fitness.

```python
if HAS_DEAP:
    def eval_knapsack(individual):
        total_v = int(np.dot(values, individual))
        overflow = max(0, int(np.dot(weights, individual)) - W)
        return (total_v - int(lam*overflow),)

    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", np.ndarray, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()
    toolbox.register("attr_bool", rng.integers, 0, 2)
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_bool, n)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    toolbox.register("evaluate", eval_knapsack)
    toolbox.register("mate", tools.cxOnePoint)
    toolbox.register("mutate", tools.mutFlipBit, indpb=0.01)
    toolbox.register("select", tools.selTournament, tournsize=3)

    pop = toolbox.population(n=80)
    hof = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("avg", np.mean); stats.register("max", np.max)

    pop, log = algorithms.eaSimple(pop, toolbox, cxpb=0.9, mutpb=0.2, ngen=150, stats=stats, halloffame=hof, verbose=False)
    print("DEAP best fitness:", hof[0].fitness.values[0])
    print("DEAP weight:", int(np.dot(weights, hof[0])), "/ capacity", W)
else:
    print("Skip DEAP portion; library not available in this environment.")
```

**Discuss in your report:** How do the best and mean curves differ between your GA and DEAP? Does DEAP converge faster or reach higher fitness? Give a hypothesis (operator details, mutation rate, selection pressure).

### Stage 3b: The traveling salesman problem

Now the GA searches over city visit orders. Given $$N$$ cities with coordinates $$\{(x_i, y_i)\}_{i=1}^N$$, find a permutation $$\pi$$ that minimizes the closed tour length

$$
L(\pi) \;=\; \sum_{k=1}^{N} d\big(\pi_k,\, \pi_{k+1}\big), \quad \text{with } \pi_{N+1} \equiv \pi_1,
$$

where $$d(i,j)$$ is the Euclidean distance. The code below is scaffolding. You write the missing operators and finish the loop.

1. Build 30 random cities and the distance matrix, and check `tour_length(np.arange(N))`. It must be a finite number, and it should drop when you reorder the cities with a nearest-neighbor tour.

```python
import numpy as np
import matplotlib.pyplot as plt
rng = np.random.default_rng(7)

# Generate toy cities on the unit square
N = 30
coords = rng.random((N, 2))  # shape (N, 2)

# Precompute distance matrix
D = np.sqrt(((coords[:,None,:] - coords[None,:,:])**2).sum(axis=2))

def tour_length(perm):
    # perm: array of city indices (permutation of range(N))
    return sum(D[perm[i], perm[(i+1) % N]] for i in range(N))
```

{:start="2"}
2. Represent a tour as a permutation of `[0, 1, ..., N-1]`, and start from random permutations.

```python
def init_perm():
    p = np.arange(N)
    rng.shuffle(p)
    return p

def init_population_perm(pop_size):
    return [init_perm() for _ in range(pop_size)]
```

{:start="3"}
3. Tournament selection works unchanged. Crossover and mutation must keep every child a valid permutation. Complete **one** crossover, `pmx_crossover` or `ordered_crossover` (Cycle Crossover is also allowed), and at least one mutation. Swap, insert and scramble mutation are all fine. Check that every child has no duplicate and no missing city.

```python
def tournament_select_perm(pop, k=3):
    idx = rng.integers(0, len(pop), size=k)
    cand = [pop[i] for i in idx]
    fit = [-tour_length(c) for c in cand]  # maximize negative length
    return cand[int(np.argmax(fit))].copy()

# TODO: Implement ONE of the permutation crossovers (PMX or OX)
def pmx_crossover(a, b, p_c=0.9):
    a, b = a.copy(), b.copy()
    if rng.random() >= p_c:
        return a, b
    n = len(a)
    i, j = sorted(rng.integers(0, n, size=2))
    # --- Your PMX implementation here ---
    # 1) Copy slice a[i:j] into child1, b[i:j] into child2
    # 2) Map remaining positions by resolving conflicts using the mapping induced by the slices
    # Return children c1, c2
    # For grading, keep the API the same:
    c1, c2 = a.copy(), b.copy()  # placeholder (replace)
    return c1, c2

# Alternative (if you prefer OX):
def ordered_crossover(a, b, p_c=0.9):
    a, b = a.copy(), b.copy()
    if rng.random() >= p_c:
        return a, b
    n = len(a)
    i, j = sorted(rng.integers(0, n, size=2))
    # --- Your OX implementation here ---
    # 1) Copy a[i:j] into c1, preserve order of remaining from b
    # 2) Copy b[i:j] into c2, preserve order of remaining from a
    c1, c2 = a.copy(), b.copy()  # placeholder (replace)
    return c1, c2

# TODO: Implement at least one permutation mutation
def swap_mutation(p, p_m=0.2):
    q = p.copy()
    if rng.random() < p_m:
        i, j = rng.integers(0, len(p), size=2)
        q[i], q[j] = q[j], q[i]
    return q

# (Optional) insert_mutation / scramble_mutation can be added similarly
```

{:start="4"}
4. Finish the loop and plot the best and mean tour length.

```python
def run_ga_tsp(pop_size=120, generations=400, p_c=0.9, p_m=0.2, k_tourn=3, elite_k=4, seed=7):
    global rng
    rng = np.random.default_rng(seed)
    pop = init_population_perm(pop_size)
    best_hist, mean_hist = [], []

    for g in range(generations):
        lengths = np.array([tour_length(ind) for ind in pop])
        best_hist.append(lengths.min())
        mean_hist.append(lengths.mean())

        # Mating
        new_pop = []
        while len(new_pop) < pop_size:
            p1 = tournament_select_perm(pop, k_tourn)
            p2 = tournament_select_perm(pop, k_tourn)
            # Choose your implemented crossover:
            c1, c2 = ordered_crossover(p1, p2, p_c=p_c)  # or pmx_crossover(...)
            c1, c2 = swap_mutation(c1, p_m=p_m), swap_mutation(c2, p_m=p_m)
            new_pop.extend([c1, c2])
        new_pop = new_pop[:pop_size]

        # Elitism: copy best tours forward
        elite_idx = np.argsort([tour_length(ind) for ind in pop])[:elite_k]
        elites = [pop[i].copy() for i in elite_idx]
        # Replace worst elites in new_pop
        worst_idx = np.argsort([tour_length(ind) for ind in new_pop])[-elite_k:]
        for wi, e in zip(worst_idx, elites):
            new_pop[wi] = e
        pop = new_pop

    lengths = np.array([tour_length(ind) for ind in pop])
    best_idx = int(np.argmin(lengths))
    return pop[best_idx], best_hist, mean_hist

best_perm, best_hist_tsp, mean_hist_tsp = run_ga_tsp()
print("Best tour length:", tour_length(best_perm))

plt.figure(figsize=(5,3))
plt.plot(best_hist_tsp, label="Best tour length")
plt.plot(mean_hist_tsp, label="Mean tour length")
plt.xlabel("Generation"); plt.ylabel("Tour length"); plt.legend(); plt.tight_layout(); plt.show()
```

{:start="5"}
5. Plot the best tour.

```python
def plot_tour(perm, title="GA TSP Tour"):
    cyc = np.r_[perm, perm[0]]
    plt.figure(figsize=(4.5,4.5))
    plt.scatter(coords[:,0], coords[:,1], c="k", s=15)
    plt.plot(coords[cyc,0], coords[cyc,1], lw=1.5)
    for i,(x,y) in enumerate(coords):
        plt.text(x, y, str(i), fontsize=7)
    plt.title(title); plt.axis("equal"); plt.tight_layout(); plt.show()

plot_tour(best_perm, title=f"GA TSP Tour (L={tour_length(best_perm):.3f})")
```

{:start="6"}
6. Optional: build a DEAP permutation GA with `tools.cxOrdered` or `tools.cxPartialyMatched`, and `tools.mutShuffleIndexes`. Compare its convergence and final length to yours.

**Discuss in your report:** Which crossover (OX or PMX) did better on your instance? How did $$p_c$$, $$p_m$$ and elitism change convergence and diversity? How does your best tour compare to a nearest-neighbor baseline?

### Stage 4: Ablations

Run at least two of these, and plot best and mean fitness per generation for each setting:

1. Population size: $$N \in \{40, 80, 160\}$$
2. Mutation rate: $$p_m \in \{0.005, 0.01, 0.05\}$$
3. Tournament size: $$k \in \{2, 3, 5\}$$
4. Crossover probability: $$p_c \in \{0.6, 0.9\}$$
5. Elitism: on or off (set `elite_k` to 0)

Discuss diversity, convergence speed and solution quality, and explain any premature convergence you see.

### Stage 5: Ethics and responsible optimization

Write a short paragraph on these three points, tied to your own choices:

- **Penalty design:** the penalty decides which constraints win.
- **Fairness:** if you were allocating resources, would the constraints exclude some groups more than others?
- **Reproducibility:** report seeds and hyperparameters so others can audit your results.

### First draft

Submit a first draft by its due date, and use the feedback in your final draft. The draft needs Stages 1 and 2 working, a plan for DEAP, the TSP crossover and your ablations, and your questions.

## What to Turn In

Submit one ZIP per student on Canvas with:

1. A notebook (or scripts) with the from-scratch GA and, if DEAP is available, the DEAP version.
2. Plots of best and mean fitness for your baseline and ablations.
3. A report of 2 to 3 pages: encoding, operators, parameter choices, results, and the sensitivity analysis.
4. Your final best solution with its feasibility check: $$\sum_i w_i x_i \le W$$ and total value $$\sum_i v_i x_i$$.
5. Optional: try a repair operator that fixes infeasible individuals instead of using a penalty, and compare.

Name files so they say whose work they are and which assignment, using the same convention as your other course files. Keep the function names used in the code above. Leave out downloaded datasets, model checkpoints, virtual environments, `__pycache__`, `.ipynb_checkpoints`, and OS and IDE files (`.DS_Store`, `.idea`, `.vscode`). If you submit a Git repository, add a `.gitignore` for them.

## How It Is Graded

The rubric has a row for each stage, then rows for on time, logistics, documentation, files, organization, naming and use of first-draft feedback. Discussion rows ask you to cite a plot or number from your own run, explain the cause, and say what you would test next.

## Self-Check

- [ ] `fitness` is checked on a small case, and each operator has a test.
- [ ] Every TSP child is a valid permutation.
- [ ] Every plot has labeled axes and a legend, and the report refers to it.
- [ ] At least two ablations are plotted with every listed setting.
- [ ] The notebook runs top to bottom, and the ZIP holds only the required items.
