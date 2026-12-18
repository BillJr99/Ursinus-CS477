# Informed Search: A* and Admissible Heuristics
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

Last time we searched without any sense of direction. Today we add one number per state, the estimated distance to the goal. The interesting part is not the algorithm, which is a small change to uniform-cost search. It is what we have to promise about that number so that we still get the best path.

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

Think of a friend giving you directions. If they say "it's about ten minutes" and it is really five, you might walk right past a quicker route because you believed the worse estimate. An overestimate lets A* skip a good path. An underestimate only makes it do extra work. For the grid question, straight-line distance is never longer than the grid path, so it is admissible.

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

F is the cheapest total cost of any path that goes through that node, as far as we can estimate. Node A has f of 7 and node B has 8, so A goes first. Notice B looks closer to the start but has a worse total. That is the benefit of looking at both parts together.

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

Only the priority changes. Uniform-cost uses g, and A star uses g plus h. Everything else is the same loop you wrote last time. The check that skips a state we have already expanded with a better cost is what stops A star from going in circles.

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

The key move is step 1. The optimal path always has a node waiting on the frontier, and admissibility says that node looks no worse than the true best cost. So a worse goal can never jump ahead of it. If you only remember one thing, remember that the heuristic's job is to be optimistic.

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

When two entries have the same f, Python would try to compare the next item, which is the state, and that can fail or give odd orderings. The counter breaks ties first-in, first-out. The path cost is 5, which is also the Manhattan distance from the corner to the corner, so the wall did not force a detour. A second wall might.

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

Manhattan distance pretends there are no walls. For the 8-puzzle, you can relax "a tile can only slide into the blank" to "a tile can move anywhere" (misplaced tiles) or to "a tile can move to any adjacent square" (sum of Manhattan distances). The second is bigger, so it is the better of the two.

</details>

## Dominance and Combining Heuristics

If $h_1(s) \le h_2(s)$ for all $s$, then $h_2$ **dominates** $h_1$. A* with $h_2$ expands no more nodes than with $h_1$ (given the same tie-breaking).

If $h_1,\dots,h_k$ are admissible, so is $h_{\max}(s)=\max_i h_i(s)$, and it dominates each one.

**Discuss:** Why is a bigger admissible heuristic always at least as good?

**Do:** Give $h_1$ and $h_2$ for the 8-puzzle, and say which dominates.

<details><summary>Speaker notes</summary>

A bigger estimate that still never overshoots is closer to the truth, so it prunes more of the frontier. That is why the best heuristics are the largest ones you can prove admissible. Taking the max of several is a free improvement.

</details>

## Variants

- **Weighted A\*:** use $f(n) = g(n) + w \cdot h(n)$ with $w \ge 1$. It expands fewer nodes but gives up optimality. With a consistent $h$, the solution costs at most $w \cdot C^*$.
- **IDA\*:** depth-first searches with a rising $f$-threshold. Memory is $O(d)$, and the result is still optimal with an admissible $h$.
- **RBFS:** a memory-bounded best-first search. It remembers the best alternative's $f$ and backs up when the current branch is worse.

A* is complete on finite graphs with positive step costs. In the worst case, time is still exponential in the solution depth, and the open list is usually what runs out of memory.

**Discuss:** When would you accept a solution that is 20% worse than optimal?

**Do:** Pick $w = 1.5$ and state the worst cost you could receive if $C^* = 10$.

<details><summary>Speaker notes</summary>

The worst case is 15. Plenty of real systems, like game maps, happily trade a slightly longer path for a much faster answer. IDA star and RBFS are for when the open list will not fit in memory. They trade some repeated work for much less storage.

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

With h of zero you get uniform-cost search, and the count shows how much work the heuristic saves. Try the same comparison on a bigger grid, since the gap grows with the size. This counter is the tool for the inconsistent-heuristic exercise below.

</details>

## Check: An Inconsistent Heuristic

Take Manhattan distance and lower it by 2 at one state. It is still admissible, because it only got smaller. It is no longer consistent, so states may be re-expanded.

**Discuss:** Why does lowering $h$ at one state break the consistency inequality for the edges into it?

**Do:** Use the counter above to measure re-expansions on a maze. Then build a case where Euclidean distance is *inadmissible* because diagonal moves cost more than $\sqrt{2}$.

<details><summary>Speaker notes</summary>

The inequality needs h at the parent to be at most the step cost plus h at the child. Lowering h at a child makes the right-hand side smaller for edges into it, and the inequality can fail. We stay admissible but lose the guarantee of one expansion per state.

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
- H. Felner, "Position Paper: Additive pattern database heuristics."

<details><summary>Speaker notes</summary>

If you only do two, do the weighted A star plot and the inconsistency count. Each one shows you a trade-off that you cannot see from the theory alone.

</details>
