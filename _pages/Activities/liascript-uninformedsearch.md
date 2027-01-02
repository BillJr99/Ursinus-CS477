<!--
author:   William M. Mongan
language: en
narrator: US English Male
comment:  Render via https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-uninformedsearch.md
import:   https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md
link:     https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-5
           https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap
-->

# Intelligent Agents and Uninformed Search: BFS, DFS, and Uniform-Cost

How does a program solve a problem it has never seen? The classical answer: describe the problem as a **space of states**, then **search** that space for a path to a goal. Today's search machinery is the base for A* and minimax later.

**By the end of today you can:**

- Write a search problem as states, actions, a transition model, step costs and a goal test
- Trace BFS, DFS and uniform-cost search by hand
- Say which one is complete and optimal, and what each costs in memory
- Explain why uniform-cost search tests for the goal when a node is expanded

<details><summary>Speaker notes</summary>

Today we learn one loop and three ways to fill it in. The loop is the same each time. The only thing that changes is which node we take off the frontier, and that single choice decides whether we get the shortest path, the cheapest path, or something that runs out of memory.

</details>

## How Today Runs

| Part | What your team does |
|---|---|
| The search problem | Write the states and actions of a maze |
| The generic loop | Trace one expansion on the board |
| BFS by hand | Order the expansions on a small graph |
| DFS and UCS | Say when each finds a cheapest path |

**Do:** Move to your team and rotate roles (Manager, Recorder, Presenter, Reflector). The Recorder keeps the team's comparison table of the three searches.

<details><summary>Speaker notes</summary>

The plan is the shape of the meeting, not a minute-by-minute script. Let a team that is productive stay on a part a little longer.

</details>

## The Maze in Your Head

Imagine standing at the entrance of a corn maze.

- Every junction is a **state**.
- Every corridor is an **action**.
- The exit is the **goal**.
- Your plan, the sequence of turns, is a **solution path**.

Different exploring personalities give different algorithms:

- **Cautious, ring by ring** (everything one turn away, then two): **breadth-first search (BFS)**.
- **Bold spelunker** (charge down one corridor, back up only when stuck): **depth-first search (DFS)**.
- **Thrifty accountant** (always extend the cheapest route so far): **uniform-cost search (UCS)**.

"Uninformed" means none of them has a compass or any estimate of how far the goal is. Adding one is what makes A* "informed."

**Discuss:** Which explorer would you hire if the maze were very wide? Very deep?

**Do:** Choose one of your own: describe a different "personality" for exploring the maze.

<details><summary>Speaker notes</summary>

Keep the maze in your head all lesson. Whenever the code looks abstract, ask which explorer it is. The wide-versus-deep question previews the memory trade-off we will see in a few slides.

</details>

## A Search Problem

A search problem has five parts:

1. **States** $S$: the possible configurations of the world.
2. **Initial state** $s_0 \in S$.
3. **Actions** $A(s)$: what we may do in state $s$.
4. **Transition model** $\mathrm{Result}(s, a)$, with **step cost** $c(s, a, s') \ge 0$.
5. **Goal test:** is this state a goal?

A **solution** is a path from $s_0$ to a goal. An **optimal** solution has the smallest total step cost.

**Example, the 8-puzzle:** states are tile arrangements (there are $9!/2 = 181{,}440$ reachable ones), actions slide the blank up, down, left or right, and every step costs 1. We never store the whole space. We generate states as we need them.

**Discuss:** What are the states, actions and goal test for a route-planning app?

**Do:** Write the five parts for a problem you choose.

<details><summary>Speaker notes</summary>

Writing down these five parts is half the work in practice. If you cannot say what the actions are, you cannot search. Generating states on demand is what lets us handle spaces too big to write down.

</details>

## The Generic Search Loop

Every uninformed algorithm is this loop with a different **frontier**, the set of discovered but unexpanded nodes:

```text
frontier  ← { start }
explored  ← {}
loop:
    if frontier is empty: return FAILURE
    node ← remove a node from frontier        # ← the ONLY line that varies!
    if node is a goal: return the path to node
    add node.state to explored
    for each child of node:
        if child.state not in explored and not in frontier:
            insert child into frontier
```

- **FIFO queue:** BFS.
- **LIFO stack:** DFS.
- **Priority queue ordered by path cost $g(n)$:** UCS.

**Discuss:** Why do we keep an `explored` set?

**Do:** Circle the one line that changes between algorithms.

<details><summary>Speaker notes</summary>

Give teams a minute with the Discuss before you take answers. Ask a team to point at the line in the loop that makes the answer true. For the Do, have each team circle a line and compare circles with a neighbor. Listen for students who treat the rest of the loop as unimportant, and ask what would break if it were missing.

</details>

---

**Day 1 ends here.** You have a search problem, the generic loop, and the vocabulary for a frontier. Day 2 runs the searches themselves, by hand and then in code.

---

## BFS by Hand

Edge costs are all 1. Start at **A**, goal is **F**:

```text
        A
       / \
      B   C
     / \    \
    D   E    F
```

1. Frontier (queue): `[A]`. Expand **A**, enqueue B and C.
2. Frontier: `[B, C]`. Expand **B**, enqueue D and E.
3. Frontier: `[C, D, E]`. Expand **C**, which generates **F**.
4. Solution: `A → C → F`, length 2. We expanded 3 nodes.

BFS expands nodes by depth, so the first goal it finds is a shallowest goal. That is optimal when all step costs are equal. The price: with branching factor $b$ and solution depth $d$, BFS stores $O(b^d)$ nodes. At $b = 10$ and $d = 10$, that is about ten billion. Memory runs out before time does.

**Discuss:** If BFS finds F while expanding C, why does it not yet expand F?

**Do:** Trace BFS again on the same tree with the goal changed to **E**.

<details><summary>Speaker notes</summary>

Have teams answer the Discuss before you retrace anything. Ask where in the loop the goal test sits and what that means for when F is found. Then give them time to trace the second goal on their own and compare expansion counts with their neighbors. Common mistake: counting generated nodes as expanded nodes.

</details>

## DFS and Its Repairs

DFS removes the **newest** node first. On the same graph it might visit `A, B, D, E, C, F` and find F last.

- It needs only $O(bm)$ memory, where $m$ is the maximum depth. That is excellent.
- It is **not optimal**. On infinite or looping spaces without an explored set, it is not even complete.

Two repairs:

1. **Depth-limited search:** do not go deeper than a cutoff $\ell$.
2. **Iterative deepening (IDS):** run depth-limited search with $\ell = 0, 1, 2, \dots$. You get BFS's completeness and, with unit costs, its optimality, using DFS's memory. Repeating the shallow levels is cheap: for $b = 10$ it adds only about 11% more expansions, because almost all the nodes sit at the deepest level.

**Discuss:** Why is repeating the shallow levels so cheap?

**Do:** Count the nodes in a complete tree with $b = 3$ at each depth from 0 to 4, then compare the deepest level with all the others together.

<details><summary>Speaker notes</summary>

Have teams build the count table on paper before anyone shares. Ask them to compare the last level with the sum of the others and to say what changes as b grows. Listen for students who count nodes per level incorrectly, and check their totals. Use the result to come back to the memory question.

</details>

## UCS: When Steps Aren't Equal

Now edges have different costs. UCS expands the frontier node with the smallest path cost so far, $g(n)$.

```text
S --1--> A --1--> G
S --------3-----> G
```

1. Frontier: `{S: 0}`. Expand S. Add A with $g=1$ and G with $g=3$.
2. Frontier: `{A: 1, G: 3}`. Expand **A**, the cheapest. G via A has $g = 1 + 1 = 2$, so keep that G.
3. Frontier: `{G: 2}`. Expand G. The goal test passes. The answer is `S → A → G`, cost **2**, not the direct edge of cost 3.

UCS applies the goal test when a node is **expanded**, not when it is generated. Otherwise step 1 would have returned the cost-3 path. UCS is optimal for any nonnegative step costs. It is Dijkstra's algorithm, and it is A* with $h(n) = 0$.

**Discuss:** What would go wrong if we tested for the goal when a node was generated?

**Do:** Change the direct edge to cost 1.5 and redo the trace. Which path wins?

<details><summary>Speaker notes</summary>

Ask teams to work the Discuss with the three-node graph before you explain anything. Have them redo the trace with the new cost and write the winning path. Listen for students who check the goal when it is first generated and ask them to find the earlier point at which they stopped. Common mistake: copying the old answer without retracing.

</details>

## All Three in Code

<!-- run: id=cs477-liascript-uninformedsearch-1 viz=env -->
```python
from collections import deque
import heapq

graph = {  # (neighbor, cost)
    'S': [('A', 1), ('G', 3)],
    'A': [('G', 1)],
    'G': [],
}

def bfs(start, goal):
    frontier = deque([[start]])
    explored = set()
    while frontier:
        path = frontier.popleft()          # FIFO
        node = path[-1]
        if node == goal: return path
        if node in explored: continue
        explored.add(node)
        for nbr, _ in graph[node]:
            frontier.append(path + [nbr])

def dfs(start, goal):
    frontier = [[start]]
    explored = set()
    while frontier:
        path = frontier.pop()              # LIFO — the only change!
        node = path[-1]
        if node == goal: return path
        if node in explored: continue
        explored.add(node)
        for nbr, _ in graph[node]:
            frontier.append(path + [nbr])

def ucs(start, goal):
    frontier = [(0, [start])]              # priority queue on g(n)
    explored = set()
    while frontier:
        cost, path = heapq.heappop(frontier)
        node = path[-1]
        if node == goal: return cost, path
        if node in explored: continue
        explored.add(node)
        for nbr, c in graph[node]:
            heapq.heappush(frontier, (cost + c, path + [nbr]))

print("BFS:", bfs('S', 'G'))   # fewest edges: S->G
print("DFS:", dfs('S', 'G'))
print("UCS:", ucs('S', 'G'))   # cheapest: (2, S->A->G)
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-uninformedsearch-1) <!-- code-viz link -->

**Discuss:** Before you run it, which of the three will return a different path from the others?

**Do:** Run it. Then add a node `B` with edges `S→B` (cost 1) and `B→G` (cost 5), and predict each algorithm's answer.

<details><summary>Speaker notes</summary>

Have teams commit to a prediction before running and write it down. After the run, ask for the answers for each algorithm and where they differed from the prediction. For the new node B, ask teams to predict first and then check. Remind them that DFS depends on neighbor order, so ask teams what order they assumed.

</details>

## Comparing the Algorithms

| Property | BFS | DFS | IDS | UCS |
|---|---|---|---|---|
| Frontier | FIFO queue | LIFO stack | DFS with growing limit | Priority queue on $g$ |
| Complete? | Yes (finite $b$) | No (infinite depth) | Yes | Yes (costs $\ge \epsilon > 0$) |
| Optimal? | Yes, if unit costs | No | Yes, if unit costs | **Yes** |
| Time | $O(b^d)$ | $O(b^m)$ | $O(b^d)$ | $O(b^{1 + \lfloor C^*/\epsilon \rfloor})$ |
| Memory | $O(b^d)$ | $O(bm)$ | $O(bd)$ | $O(b^{1 + \lfloor C^*/\epsilon \rfloor})$ |

$d$ is the shallowest goal depth, $m$ the maximum depth, $C^*$ the optimal cost and $\epsilon$ the minimum step cost.

**Discuss:** Memory is your binding constraint and all steps cost 1. Which do you choose?

**Do:** Pick a real problem and choose an algorithm from the table. Write your reason in one line.

**You've succeeded when** your reason names a property of the frontier, not just the running time.

<details><summary>Speaker notes</summary>

Ask teams to state their memory-constrained choice and a reason before you discuss. For the Do, collect a few problems and choices and ask the class to challenge them. Listen for reasons that mention the cost structure of the problem and not just a favorite algorithm. Use the closing line to point to the next two modules.

</details>

## Check Yourself

You are searching a space where every action costs 1 and memory is your binding constraint. Which algorithm gives an optimal solution with the least memory?

[( )] Breadth-first search.
[( )] Depth-first search without a depth limit.
[(X)] Iterative deepening search.
[( )] Uniform-cost search.

In the UCS worked example, why is the goal test applied when a node is *expanded* rather than when it is *generated*?

[(X)] A goal generated early may still be reachable by a cheaper path not yet discovered.
[( )] It makes the algorithm run faster.
[( )] Generated nodes have no path cost yet.
[( )] It is a historical convention with no correctness consequence.

**Looking ahead:** replace "find a path" with "find a good configuration" and you get **local search and genetic algorithms**, which is the next module. Later, order the frontier by $g(n) + h(n)$ and you get **A\*** (the *Informed Search* module), and replace "reach a goal" with "outsmart an opponent" and you get **minimax** (the *Heuristic Search* module).

> Web crawlers, "friend of a friend" features and puzzle solvers use variants of these searches. Pick one and identify its states and actions, and say why its designers might choose BFS-like or DFS-like exploration.

<details><summary>Speaker notes</summary>

If you missed the first question, revisit the table. If you missed the second, revisit the UCS trace and the generated-versus-expanded rule. Bring your crawler or puzzle answer to our next class.

</details>

## Reflection

Take five minutes and write one sentence for each of these.

- **Personal.** What idea from today changed how you think about a search you use every day?
- **Technical.** What is one question you still have about frontier order and completeness?
- **Societal.** Who benefits and who is affected by a system that routes or schedules people?

**Do:** Post your three sentences in the team chat before you leave.

<details><summary>Speaker notes</summary>

Collect the personal line informally. The point is that the technical work connects to a system they already use and to a decision that lands on someone else.

</details>
