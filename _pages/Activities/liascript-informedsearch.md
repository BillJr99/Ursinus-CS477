<!--
author:   William M. Mongan
language: en
narrator: US English Male

comment: Render with https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-informedsearch.md

import: https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md

link:   https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-4
        https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap
-->

# Informed Search: A* and Admissible Heuristics

Uninformed search treats every direction alike. A* uses a heuristic, an estimate of the remaining cost, to head toward the goal and still return a cheapest path. The heuristic has to satisfy one rule for that guarantee to hold.

**By the end of today you can:**

- Compute $f(n) = g(n) + h(n)$ and say which node A* expands next
- Check whether a heuristic is admissible, and whether it is consistent
- Explain why an admissible heuristic keeps A* optimal
- Design a heuristic by relaxing a problem
- Describe what weighted A* and IDA* trade away or save

<details><summary>Speaker notes</summary>

Earlier we searched without any sense of direction. Today we add one number per state, the estimated distance to the goal. The interesting part is not the algorithm, which is a small change to uniform-cost search. It is what we have to promise about that number so that we still get the best path.

</details>

## How Today Runs

| Part | What your team does |
|---|---|
| The idea | Compute $f$ for nodes on a small graph |
| The rule | Test heuristics for admissibility and consistency |
| The code | Run A* on a grid and count expansions |
| Variants | Predict what weighted A* gives up |

Notebooks for after class:

- A* step by step: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/A_star_step_by_step.ipynb) [cell 3](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-a-star-step-by-step-3) [cell 4](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-a-star-step-by-step-4) [cell 5](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-a-star-step-by-step-5) [cell 6](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-a-star-step-by-step-6) [cell 7](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-a-star-step-by-step-7) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-a-star-step-by-step-9) [cell 10](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-a-star-step-by-step-10) <!-- code-viz link -->
- A* with graphics: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/AStar_Search_With_Graphics.ipynb) [cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-astar-search-with-graphics-1) [cell 5](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-astar-search-with-graphics-5) [cell 6](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-astar-search-with-graphics-6) [cell 7](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-astar-search-with-graphics-7) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-astar-search-with-graphics-8) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-astar-search-with-graphics-9) <!-- code-viz link -->

**Do:** Move to your team and rotate roles (Manager, Recorder, Presenter, Reflector). Run the setup cell on the next slide.

<details><summary>Speaker notes</summary>

Do the hand work first, then the code. If you can predict which node A* expands, the code will read like a confirmation. Anything we skip is in the notebooks.

</details>

## Setup

<!-- run: id=cs477-liascript-informedsearch-1 viz=env -->
```python
import heapq
from typing import Dict, Tuple, Callable, List

print("A* utilities ready.")
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-informedsearch-1) <!-- code-viz link -->

**Do:** Run the cell. The later code cells use what it imports.

<details><summary>Speaker notes</summary>

This only imports a few tools. Keep the page open, since the A* code a few slides on needs `heapq` and the type names from here.

</details>

## The Problem and the Heuristic

A search problem has states $\mathcal{S}$, a start $s_0$, actions $A(s)$, a successor $T(s,a)$, a positive step cost $c(s,a)$ and a goal set $\mathcal{G}$. The path cost is $g(s) = \sum c(s_i,a_i)$. We want a least-cost path to any goal.

A **heuristic** $h(s) \ge 0$ estimates the cheapest remaining cost to a goal. Let $h^*(s)$ be the true remaining cost.

- **Admissible:** $h(s) \le h^*(s)$ for every $s$. It never overestimates.
- **Consistent:** for every step $s \xrightarrow{a} s'$, $h(s) \le c(s,a) + h(s')$, and $h(g) = 0$ at a goal.

Consistency implies admissibility. With a consistent heuristic, $f$ never decreases along a path.

**Discuss:** Why is "never overestimates" the sensible rule? What goes wrong if $h$ is too big?

**Do:** On the grid, state whether the straight-line distance to the goal is admissible when you can only move up, down, left or right.

<details><summary>Speaker notes</summary>

Let teams argue the Discuss before you take answers. A friend giving directions is a good analogy to offer if they stall. For the Do, ask teams to say what rule the grid moves follow and compare it with what the straight line assumes. Listen for students who answer yes or no without a reason, and ask for the reason.

</details>

## A*: The Evaluation Function

A* always expands the frontier node with the smallest

$$
f(n) = g(n) + h(n),
$$

where $g(n)$ is the cost so far and $h(n)$ is the estimated cost to go.

- With $h = 0$, A* is uniform-cost search.
- With $g$ ignored, it is greedy best-first search, which is fast but not optimal.

**Discuss:** What does $f$ say about a node, in plain words?

**Do:** Given $g = 4$, $h = 3$ for node A and $g = 2$, $h = 6$ for node B, which does A* expand first?

<details><summary>Speaker notes</summary>

Ask students to put f in their own words before you take any. For the Do, have teams compute both values and say which node goes first and why, then ask whether the node nearer the start was the right pick. Listen for students who look only at g or only at h.

</details>

## The Algorithm

```text
function ASTAR(start, is_goal, neighbors, cost, h):
    open := priority-queue ordered by f = g + h
    push start with g(start)=0, f(start)=h(start)
    closed := empty map  # best known g for each state

    while open not empty:
        n := pop node with smallest f
        if is_goal(n.state): return reconstruct_path(n)
        if n.state in closed and n.g >= closed[n.state]: continue
        closed[n.state] := n.g
        for (s2, a) in neighbors(n.state):
            g2 := n.g + cost(n.state, a, s2)
            f2 := g2 + h(s2)
            push/update (s2, g2, f2, parent=n, via=a)
    return failure
```

The goal test happens when a node is **popped**, as in uniform-cost search. On ties in $f$, preferring larger $g$ can reduce re-expansions.

**Discuss:** Which single line is different from uniform-cost search?

**Do:** Trace the first three pops on a graph of your choice and write each node's $f$.

<details><summary>Speaker notes</summary>

Have teams compare this loop with their uniform-cost code from the search unit, line by line, before anyone answers. Listen for students who point at the right place but cannot say why it matters. For the Do, ask teams to show their first three pops on the board and check each f value with the class.

</details>

## Why A* Is Optimal

Suppose $h$ is admissible, and the search keeps the best $g$ for each state. Let $C^*$ be the optimal cost.

1. Some node $n^*$ on an optimal path is always on the frontier, and $f(n^*) \le C^*$ because $h$ never overestimates.
2. Suppose A* popped a suboptimal goal $\hat{G}$ with cost $C' > C^*$ first. Then $f(\hat{G}) = C' > f(n^*)$.
3. But A* pops the smallest $f$, so it would have popped $n^*$ first. That is a contradiction.

With a consistent $h$, each state is expanded at most once, because

$$
f(s') = g(s)+c + h(s') \ge g(s) + h(s) = f(s).
$$

With an admissible but inconsistent $h$, a state may be expanded again when a better $g$ arrives later, so the closed list must keep the best $g$.

**Discuss:** In step 1, where exactly did we use admissibility?

**Do:** Write the proof in three short sentences in your own words.

<details><summary>Speaker notes</summary>

Give teams a minute to find the step before you discuss it. Have them write the proof in three sentences and read a few aloud. Common mistake: restating the conclusion as a reason. If teams stall, ask what A* would pop first if h overestimated at that node.

</details>

## A* in Python

```python
def astar(start, is_goal, neighbors, cost, h):
    # Heap entries: (f, tie, g, state). The tie counter keeps heapq from comparing states.
    open_heap = [(h(start), 0, 0.0, start)]
    closed: Dict[object, float] = {}                 # best g expanded so far
    parent: Dict[object, Tuple[object, object]] = {start: (None, None)}  # state -> (previous state, action)
    best_g: Dict[object, float] = {start: 0.0}
    tie = 0

    while open_heap:
        f, _, g, s = heapq.heappop(open_heap)
        if is_goal(s):
            path = []
            cur = s
            while cur is not None:
                prev, act = parent[cur]
                path.append((cur, act))
                cur = prev
            path.reverse()
            return path, g

        if s in closed and g >= closed[s]:
            continue
        closed[s] = g

        for s2, act in neighbors(s):
            g2 = g + cost(s, act, s2)
            if g2 >= best_g.get(s2, float("inf")):
                continue                              # not better than a path we already know
            best_g[s2] = g2
            parent[s2] = (s, act)
            tie += 1
            heapq.heappush(open_heap, (g2 + h(s2), tie, g2, s2))
    return None, float("inf")

# Tiny grid demo (4-connected, unit cost)
W, H = 4, 3
walls = {(1,1)}
def inb(x,y): return 0 <= x < W and 0 <= y < H and (x,y) not in walls
moves = [(1,0),(-1,0),(0,1),(0,-1)]
start, goal = (0,0), (3,2)
def is_goal(s): return s == goal
def neighbors(s):
    x,y = s
    for dx,dy in moves:
        nx,ny = x+dx, y+dy
        if inb(nx,ny): yield (nx,ny), (dx,dy)
def cost(s,a,s2): return 1.0
def h_manhattan(s): return abs(s[0]-goal[0]) + abs(s[1]-goal[1])

path, total = astar(start, is_goal, neighbors, cost, h_manhattan)
print("Path cost:", total)
print("Path:", path)
```

**Discuss:** Why does the heap entry carry a `tie` counter?

**Do:** Run it. Then add a wall at `(2, 1)` and predict whether the cost changes.

<details><summary>Speaker notes</summary>

Ask for the tie counter reason before you explain anything. Have teams predict the wall change in writing before they run. Afterward ask each team to say what they expected and what the run showed. Listen for students who reason from the grid picture rather than guessing.

</details>

## Designing Admissible Heuristics

Relax the problem. Drop a rule, solve the easier problem exactly, and use its cost as $h$. A cheaper problem has a cost no larger than the original, so $h_{\text{relax}} \le h^*$.

- **Grid, 4-connected, unit cost:** Manhattan distance is admissible, and it is also consistent.
- **Continuous space:** Euclidean distance lower-bounds any path.
- **Pattern databases:** precompute exact distances in a simplified version of the problem, then look them up.

To test consistency, check every edge $s \to s'$ for $h(s) \le c(s,a) + h(s')$.

**Discuss:** What rule did Manhattan distance relax, compared with the real grid with walls?

**Do:** For the 8-puzzle, name two relaxations and say which heuristic each gives.

<details><summary>Speaker notes</summary>

Let teams work out their relaxations before you compare them. Listen for the phrase of which rule was dropped. Ask each team which of their two heuristics they expect to be larger and why. Accept any valid relaxation, and check that the team can state the rule it dropped.

</details>

## Dominance and Combining Heuristics

If $h_1(s) \le h_2(s)$ for all $s$, then $h_2$ **dominates** $h_1$. A* with $h_2$ expands no more nodes than with $h_1$ (given the same tie-breaking).

If $h_1,\dots,h_k$ are admissible, so is $h_{\max}(s)=\max_i h_i(s)$, and it dominates each one.

**Discuss:** Why is a bigger admissible heuristic always at least as good?

**Do:** Give $h_1$ and $h_2$ for the 8-puzzle, and say which dominates.

<details><summary>Speaker notes</summary>

Have teams write a short reason before you take answers. Connect it to the frontier: ask what a larger h does to which nodes get popped. For the Do, check that students can say which of their two heuristics is larger at every state, not just at one example. Common mistake: calling a heuristic bigger because it looks harder to compute.

</details>

## Variants

- **Weighted A\*:** use $f(n) = g(n) + w \cdot h(n)$ with $w \ge 1$. It expands fewer nodes but gives up optimality. With a consistent $h$, the solution costs at most $w \cdot C^*$.
- **IDA\*:** depth-first searches with a rising $f$-threshold. Memory is $O(d)$, and the result is still optimal with an admissible $h$.
- **RBFS:** a memory-bounded best-first search. It remembers the best alternative's $f$ and backs up when the current branch is worse.

A* is complete on finite graphs with positive step costs. In the worst case, time is still exponential in the solution depth, and the open list is usually what runs out of memory.

**Discuss:** When would you accept a solution that is 20% worse than optimal?

**Do:** Pick $w = 1.5$ and state the worst cost you could receive if $C^* = 10$.

<details><summary>Speaker notes</summary>

Have teams compute the bound on their own before you confirm it. For the Discuss, collect real examples from the class, and ask what they gain and what they risk. Listen for students who treat the bound as the expected cost rather than the worst case.

</details>

## Counting Expansions

```python
def astar_counting(start, is_goal, neighbors, cost, h):
    import heapq
    open_heap = [(h(start), 0.0, start, None)]
    closed: Dict[object,float] = {}
    expansions = 0
    while open_heap:
        f,g,s,parent = heapq.heappop(open_heap)
        if is_goal(s):
            return g, expansions
        if s in closed and g >= closed[s]:
            continue
        closed[s] = g
        expansions += 1
        for s2,a in neighbors(s):
            g2 = g + cost(s,a,s2)
            if s2 in closed and g2 >= closed[s2]:
                continue
            heapq.heappush(open_heap, (g2 + h(s2), g2, s2, s))
    return float("inf"), expansions
```

**Discuss:** Which should expand more nodes on this grid: Manhattan distance or $h = 0$?

**Do:** Run it with the Manhattan heuristic and with `lambda s: 0`. Report both counts.

<details><summary>Speaker notes</summary>

Have teams predict before they run and write their prediction. Ask them to report both counts and say what the gap means. Offer a larger grid to teams that finish early. Remind them the counter is the tool they need for the inconsistency exercise next.

</details>

## Check: An Inconsistent Heuristic

Take Manhattan distance and lower it by 2 at one state. It is still admissible, because it only got smaller. It is no longer consistent, so states may be re-expanded.

**Discuss:** Why does lowering $h$ at one state break the consistency inequality for the edges into it?

**Do:** Use the counter above to measure re-expansions on a maze. Then build a case where Euclidean distance is *inadmissible* because diagonal moves cost less than $\sqrt{2}$.

**You've succeeded when** your two counts differ and you can say which heuristic caused the re-expansions.

<details><summary>Speaker notes</summary>

Give teams a few minutes to try an edge by hand before you discuss. Listen for students who check the inequality on edges out of the lowered state rather than into it. Ask teams to show one concrete edge where the inequality fails. For the Do, circulate and check their re-expansion counts against the same maze.

</details>

## Practice and Reading

1. **Dominance:** compare Manhattan and Chebyshev distance on an 8-connected grid, and verify that the second dominates. Compare expansions.
2. **Weighted A\*:** vary $w \in \{1.0, 1.2, 1.5, 2.0\}$. Plot cost against expansions and check the bound.
3. **IDA\*:** implement it on the same grid. Compare memory and node generations with A*.
4. **Pattern database:** build one for a subset of sliding-tile puzzle tiles and combine it with Manhattan using the max.
5. **Inconsistency:** quantify the re-expansions of an admissible but inconsistent heuristic on a maze.

**Reading:**

- S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, chapters on informed search and heuristics.
- R. E. Korf, "Real-time heuristic search" and "Depth-first iterative-deepening."
- A. Felner, R. E. Korf and S. Hanan, ["Additive Pattern Database Heuristics,"](https://arxiv.org/abs/1107.0050) *Journal of Artificial Intelligence Research* 22, 2004.

<details><summary>Speaker notes</summary>

If you only do two, do the weighted A star plot and the inconsistency count. Each one shows you a trade-off that you cannot see from the theory alone.

</details>

## Reflection

Take five minutes and write one sentence for each of these.

- **Personal.** What idea from today changed how you think about a search you use every day?
- **Technical.** What is one question you still have about admissibility and consistency?
- **Societal.** Who benefits and who is affected by a system that routes or schedules people?

**Do:** Post your three sentences in the team chat before you leave.

<details><summary>Speaker notes</summary>

Collect the personal line informally. The point is that the technical work connects to a system they already use and to a decision that lands on someone else.

</details>
