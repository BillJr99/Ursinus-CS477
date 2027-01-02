---
layout: textbook
permalink: /Tutorials/SearchOnGraphs
title: "CS477: Search on Graphs, from BFS to A*"

info:
  coursenum: CS477
  eyebrow: "Tutorial"
  numbering: false
  objectives:
    - "Traced BFS and DFS on a small unweighted graph and said which one is complete"
    - "Traced uniform-cost search on a weighted graph and explained the generated-versus-expanded rule"
    - "Computed f(n) = g(n) + h(n) by hand and checked that a heuristic is admissible"
    - "Ran BFS, DFS, UCS and A* in Python and compared the paths they return"

tags:
  - search
  - assignment-companion
---

## Learning Goals

By the end of this page you can trace breadth-first, depth-first, uniform-cost and A* search by hand on a small
graph, and run all four in Python. The class decks argue the theory; this page works the traces.

## An unweighted graph for BFS and DFS

```
    S
   / \
  A   B
  |   |
  G   G
```

BFS uses a first-in-first-out frontier. From S it adds A then B; it expands A, which adds G; then it expands B;
then it expands G and stops. Expansion order: **S, A, B, G**. The path is S-A-G.

DFS uses a last-in-first-out frontier. From S it pushes A then B; it pops B first (last in), expands B, pushes
G; it pops G and stops. Expansion order: **S, B, G**. The path is S-B-G. DFS is not optimal in general; BFS is
optimal when every step costs the same.

## A weighted graph for UCS and A*

```
S --1--> A --1--> G
S --3---------> G
```

Uniform-cost search expands the frontier node with the smallest path cost $$g(n)$$:

1. Frontier $$\{S: 0\}$$. Expand S. Add A ($$g=1$$) and G ($$g=3$$).
2. Frontier $$\{A: 1, G: 3\}$$. Expand A. G through A has $$g = 2$$, which beats 3.
3. Frontier $$\{G: 2\}$$. Expand G. The path is S-A-G, cost **2**, not the direct cost-3 edge.

The goal test runs when a node is **expanded**, not when it is generated. If it ran when G was generated, UCS
would have returned the cost-3 path at step 1.

A* adds a heuristic $$h(n)$$, an estimate of the remaining cost, and expands the smallest
$$f(n) = g(n) + h(n)$$. Take $$h(S) = 2$$, $$h(A) = 1$$, $$h(G) = 0$$. These never overestimate the true remaining
cost, so the heuristic is **admissible**:

1. Frontier $$\{S: f = 0 + 2 = 2\}$$. Expand S. A has $$f = 1 + 1 = 2$$; G has $$f = 3 + 0 = 3$$.
2. Frontier $$\{A: 2, G: 3\}$$. Expand A. G through A has $$f = 2 + 0 = 2$$.
3. Frontier $$\{G: 2\}$$. Expand G. The path is S-A-G, cost **2**.

With $$h = 0$$, A* is UCS. A consistent heuristic with larger values never makes A* expand more nodes, apart from ties, and often saves many.

## The same four in Python

```python
from collections import deque
import heapq

def bfs(graph, start, goal):
    frontier = deque([[start]])
    while frontier:
        path = frontier.popleft()
        node = path[-1]
        if node == goal:
            return path
        for nbr in graph.get(node, {}):
            if nbr not in path:
                frontier.append(path + [nbr])

def dfs(graph, start, goal):
    frontier = [[start]]
    while frontier:
        path = frontier.pop()
        node = path[-1]
        if node == goal:
            return path
        for nbr in graph.get(node, {}):
            if nbr not in path:
                frontier.append(path + [nbr])

def ucs(graph, start, goal):
    frontier = [(0, [start])]
    while frontier:
        cost, path = heapq.heappop(frontier)
        node = path[-1]
        if node == goal:
            return cost, path
        for nbr, c in graph.get(node, {}).items():
            if nbr not in path:
                heapq.heappush(frontier, (cost + c, path + [nbr]))

def astar(graph, start, goal, h):
    frontier = [(h(start), 0, [start])]
    while frontier:
        f, cost, path = heapq.heappop(frontier)
        node = path[-1]
        if node == goal:
            return cost, path
        for nbr, c in graph.get(node, {}).items():
            if nbr not in path:
                g2 = cost + c
                heapq.heappush(frontier, (g2 + h(nbr), g2, path + [nbr]))

unit_graph = {"S": ["A", "B"], "A": ["G"], "B": ["G"], "G": []}
weighted = {"S": {"A": 1, "G": 3}, "A": {"G": 1}, "G": {}}
h = {"S": 2, "A": 1, "G": 0}
print("BFS:", bfs(unit_graph, "S", "G"))
print("DFS:", dfs(unit_graph, "S", "G"))
print("UCS:", ucs(weighted, "S", "G"))
print("A*:", astar(weighted, "S", "G", lambda n: h[n]))
```

Output:

```
BFS: ['S', 'A', 'G']
DFS: ['S', 'B', 'G']
UCS: (2, ['S', 'A', 'G'])
A*: (2, ['S', 'A', 'G'])
```

## You've succeeded when

- You can trace UCS on the weighted graph and explain why the goal test is on expansion.
- You can say what admissibility means and check the three heuristic values above.
- You can predict which of BFS and DFS returns S-A-G on the unweighted graph.

## Try this

- Change the direct edge S-G to cost 1.5 and retrace UCS. Which path wins?
- Set $$h(A) = 0$$ and rerun A*. Does it still return the optimal path? Is it still admissible?

## Links

- [Uninformed Search class deck]({{ site.lia_viewer_url }}{{ site.raw_pages_url }}Activities/liascript-uninformedsearch.md).
- [Informed Search class deck]({{ site.lia_viewer_url }}{{ site.raw_pages_url }}Activities/liascript-informedsearch.md).
- [A* step-by-step notebook](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/A_star_step_by_step.ipynb).
