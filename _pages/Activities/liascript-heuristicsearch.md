<!--
author:   William M. Mongan
language: en
narrator: US English Male

comment: Render with https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-heuristicsearch.md

import: https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md

link:   https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-4
        https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap
-->

# Heuristic Search: Hill Climbing and Minimax

Some problems have too many states to search exhaustively. Two ways around that: climb toward better states using only local information, or search a game tree against an opponent who is trying to beat you.

**By the end of today you can:**

- Run hill climbing and explain where it gets stuck
- Choose a remedy: sideways moves, first-choice, or random restarts
- Compute a minimax value by hand on a small game tree
- Show which branches alpha-beta pruning skips, and why that is safe

<details><summary>Speaker notes</summary>

Today has two halves. Hill climbing has one player and one objective, and we only look at neighbors. Minimax has two players with opposite goals. Both rely on a heuristic, which is a cheap guess at how good a state is, and both can be fooled by a bad one.

</details>

## How Today Runs

| Part | What your team does |
|---|---|
| Hill climbing | Run the climber on a toy landscape, then break it |
| Remedies | Add restarts and first-choice, and compare |
| Minimax | Evaluate a small tree by hand |
| Alpha-beta | Cross out the branches that cannot matter |
| Connect-4 | Choose an evaluation function |

Colab notebooks for each part (open them after class if we run out of time):

- Hill climbing: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/HillClimbing_Pacman_From_Scratch.ipynb) [Visualize cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-hillclimbing-pacman-from-scratch-1) <!-- code-viz link -->
- Minimax: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/Minimax_Tutorial.ipynb) [cell 2](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-minimax-tutorial-2) [cell 3](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-minimax-tutorial-3) [cell 4](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-minimax-tutorial-4) [cell 5](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-minimax-tutorial-5) <!-- code-viz link -->
- Connect-4 with alpha-beta: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/Connect4_Minimax_AlphaBeta_From_Scratch.ipynb) [Visualize cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-connect4-minimax-alphabeta-from-scratch-1) <!-- code-viz link -->

**Do:** Move to your team and rotate roles (Manager, Recorder, Presenter, Reflector). The Recorder keeps one running list of "ways this algorithm fails."

<details><summary>Speaker notes</summary>

Keep that failure list. By the end you will have a short list for each algorithm, and the list is more useful than the algorithm's code when you decide what to use on a new problem.

</details>

## Setup

<!-- run: id=cs477-liascript-heuristicsearch-1 viz=env -->
```python
import math
import random
from typing import Callable, Iterable, Tuple, Optional, List

random.seed(42)
print("Utilities ready.")
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-heuristicsearch-1) <!-- code-viz link -->

**Do:** Run this cell first. The later cells reuse it.

<details><summary>Speaker notes</summary>

This only imports a few helpers and fixes the random seed so we all get the same numbers. Later cells depend on it, so run it before anything else.

</details>

## Hill Climbing: The Idea

We have states, a **neighbor** function, and a score $f(s)$ to maximize. We can only look at the neighbors of where we stand.

```text
function HILL-CLIMB(s, f, N):
    repeat:
        s_best := argmax_{s' in N(s)} f(s')
        if f(s_best) <= f(s): return s
        s := s_best
```

Each step costs one evaluation per neighbor. The loop stops when no neighbor is strictly better.

**Discuss:** You are on a foggy mountain and can only see one step in each direction. What strategy are you using? When does it fail?

**Do:** Sketch a one-dimensional landscape where this strategy gets stuck. Label the spot.

<details><summary>Speaker notes</summary>

Give teams a minute to sketch before anyone speaks. Listen for whether they name more than one kind of stuck spot, and ask them to say what the climber sees at that spot. Draw two or three of the sketches on the board and let the class compare them. Do not name the hazards yourself until teams have offered theirs.

</details>

## Run It

<!-- run: id=cs477-liascript-heuristicsearch-2 viz=env setup=cs477-liascript-heuristicsearch-1 -->
```python
def hill_climb(s0, f: Callable, neighbors: Callable) -> Tuple:
    s = s0
    while True:
        nbrs = list(neighbors(s))
        if not nbrs:
            return s
        s_best = max(nbrs, key=f)
        if f(s_best) <= f(s):
            return s
        s = s_best

# Toy landscape: integers with a concave parabola and small noise
def f_int(x: int) -> float:
    return -(x-7)**2 + 50 + (0.05 if x % 5 == 0 else 0.0)

def N_int(x: int) -> Iterable[int]:
    yield x - 1
    yield x + 1

sol = hill_climb(0, f_int, N_int)
print("Local optimum:", sol, "value:", f_int(sol))
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-heuristicsearch-2) <!-- code-viz link -->

**Discuss:** The true peak of this parabola is at $x = 7$, but the function adds $0.05$ at every multiple of 5. Predict where the climber stops from $x = 0$.

**Do:** Run it, then change the start to `13` and predict again.

<details><summary>Speaker notes</summary>

Have teams commit to a prediction in writing before they run anything. After the run, ask each team to explain the result in terms of the numbers around the bonus, not just report it. Then have them predict from 13 and check. If a team wants to try a bigger bonus, encourage it. Listen for students who treat any bump as a trap.

</details>

## Fixing the Failures

1. **First-choice:** pick neighbors at random and take the first improvement. Cheaper when there are many neighbors.
2. **Sideways moves:** allow equal-valued moves for up to $k$ steps to cross plateaus. Risk: cycling.
3. **Random restart:** run again from random starts and keep the best. If one run finds the global optimum with probability $p$, then $r$ runs succeed with probability $1-(1-p)^r$.
4. **Simulated annealing:** sometimes accept a worse move, with probability $\exp(-\Delta/T)$, where the temperature $T$ falls over time. Slow cooling is needed for a guarantee.

Plain hill climbing is not complete and not optimal. It uses constant extra space.

**Discuss:** Which remedy would you use for a landscape with many separate peaks? Which for a wide flat plateau?

**Do:** Run the next cell and report how often 25 restarts find $x = 7$.

<details><summary>Speaker notes</summary>

Let teams argue for their choices before you comment. Accept any remedy that comes with a reason tied to the shape of the landscape. Push back on answers that give no reason. Tell them annealing returns in the optimization module, so they need only a first impression today.

</details>

## First-Choice and Random Restart

<!-- run: id=cs477-liascript-heuristicsearch-3 viz=env setup=cs477-liascript-heuristicsearch-1,cs477-liascript-heuristicsearch-2 -->
```python
def first_choice_hc(s0, f, neighbors, max_checks=1000):
    s = s0
    for _ in range(max_checks):
        # sample neighbors in random order; accept the first improvement
        candidates = list(neighbors(s))
        random.shuffle(candidates)
        for s2 in candidates:
            if f(s2) > f(s):
                s = s2
                break
        else:
            return s  # no improvement found
    return s

def random_restart_hc(mk_random_state: Callable, f, neighbors, restarts=20):
    best = None
    for _ in range(restarts):
        s0 = mk_random_state()
        sol = hill_climb(s0, f, neighbors)
        if best is None or f(sol) > f(best):
            best = sol
    return best

# Demonstration
mk_state = lambda: random.randint(-50, 50)
best = random_restart_hc(mk_state, f_int, N_int, restarts=25)
print("RR-HC best:", best, "value:", f_int(best))
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-heuristicsearch-3) <!-- code-viz link -->

**Do:** Change `restarts` to 1, then to 25, and run each several times. What changes?

<details><summary>Speaker notes</summary>

Ask teams to run each setting several times and write down what they see before they interpret it. Circulate and ask what they would need to change in the landscape to see a difference. Allow about five minutes. Some teams will report no change; ask them to say why before you tell them anything.

</details>

## Hill Climbing on Pacman

For a Pacman state with position $p$, food set $F$ and ghosts $G$, a heuristic score might be

$$
h(s) = -\alpha \cdot d(p, \text{nearest food}) - \beta \cdot |F| + \gamma \cdot \min_{g \in G} d(p, g),
$$

with positive weights $\alpha, \beta, \gamma$. We maximize $h$, so closer food, less food left and farther ghosts all count as improvement.

**Discuss:** Describe a Pacman position where this score leads the climber into a trap.

**Do:** Choose weights that make Pacman cautious, then weights that make it greedy.

<details><summary>Speaker notes</summary>

Ask for concrete positions drawn on the board, with Pacman, ghost and food marked. Listen for students who reason about both terms of the score at once. If teams stall, ask what each term wants Pacman to do at that spot. Weight choices should come with a stated reason.

</details>

## Check: Hill-Climbing Choices

Which variant takes an uphill step without evaluating every neighbor?

[(X)] First-Choice
[( )] Steepest-Ascent
[( )] Pure Random Walk
[( )] Deterministic Gradient with $k=0$

**Do:** With your team, write the one-line reason for your answer before you look at the options again.

<details><summary>Speaker notes</summary>

Make teams write their reason before they look at the options again. Collect a few reasons aloud and ask the class to challenge them. Listen for reasons about evaluation cost per step, and for students who confuse crossing a plateau with optimizing well. Ask about any option a team ruled out and why.

</details>

## Games: The Minimax Model

Two players, take turns, no chance, everything visible, and one player's gain is the other's loss. MAX wants a large utility $U$, and MIN wants a small one.

The **minimax value** of a state:

$$
V^*(s) = \begin{cases}
U(s) & \text{if } s \text{ is terminal} \\
\max_{a} V^*(T(s,a)) & \text{if MAX moves} \\
\min_{a} V^*(T(s,a)) & \text{if MIN moves}
\end{cases}
$$

We assume both players play perfectly. On a tree with branching factor $b$ and depth $d$, minimax looks at $O(b^d)$ nodes.

**Discuss:** Why does MAX assume MIN will pick the worst outcome for MAX?

**Do:** Write one sentence saying what the value of the root means in plain words.

<details><summary>Speaker notes</summary>

Give students a minute to write their sentence, then read two or three aloud. Listen for answers that mention the opponent's behavior and for those that treat the root value as a prediction. Ask what changes if MIN plays badly. Keep the discussion on the guarantee, not on the arithmetic.

</details>

## Minimax With a Depth Limit

```text
function MINIMAX(s, depth, eval):
    if TERMINAL(s) or depth = 0:
        return eval(s)
    if P(s) = MAX:
        return max over a of MINIMAX(T(s,a), depth-1, eval)
    else:
        return min over a of MINIMAX(T(s,a), depth-1, eval)
```

We rarely reach the end of a game, so at the depth limit we call an **evaluation function** `eval(s)` that guesses the outcome. A good one is cheap and correlates with the true result. Typical features: material (piece counts), mobility (legal moves), and position (center control, safety).

**Discuss:** What happens if `eval` is wrong in a way that always favors MAX?

**Do:** For tic-tac-toe, list three features you would put in `eval` and say which is cheapest to compute.

<details><summary>Speaker notes</summary>

Have teams discuss before you take answers. Listen for students who connect a biased evaluation to the moves MAX chooses. For the Do, ask a few teams to read their three features and defend the cheapest one. Come back to the trade between search depth and evaluation quality once they have said what they think.

</details>

## Alpha-Beta Pruning

Keep two bounds while searching: $\alpha$, the best value MAX can already get on this path, and $\beta$, the best MIN can already get. If a node cannot change the choice above it, skip its remaining children.

A hand trace and the code are in the tutorial [Minimax and Alpha-Beta Pruning](https://www.billmongan.com/Ursinus-CS477/Tutorials/MinimaxAlphaBeta).

Pruning never changes the root's value, because a pruned branch cannot affect it. With perfect move ordering the time drops from $O(b^d)$ to $O(b^{d/2})$. Space stays $O(d)$. With bad ordering, you get plain minimax.

Pruning never changes the root's value, because a pruned branch cannot affect it. With perfect move ordering the time drops from $O(b^d)$ to $O(b^{d/2})$. Space stays $O(d)$. With bad ordering, you get plain minimax.

**Discuss:** Why does the order we examine moves change how much we prune?

**Do:** Write the two cutoff conditions in your own words.

<details><summary>Speaker notes</summary>

Ask a pair to act out the search on a tiny tree at the board before the class discusses. Have teams write both cutoff conditions in their own words and compare. Common mistake: swapping which bound goes with which player. Tie the discussion to the order they would examine moves, not to the code.

</details>

## Trace It By Hand

```text
           MAX
         /     \
       MIN     MIN
      / | \   /   \
     3  12 8  2   14
```

1. Left MIN: $\min(3, 12, 8) = 3$. The root now has $\alpha = 3$.
2. Right MIN: the first child is 2, so $\beta = 2$.
3. Since $\alpha = 3 \ge \beta = 2$, skip the leaf 14.
4. Root value: $\max(3, 2) = 3$.

<!-- run: id=cs477-liascript-heuristicsearch-4 viz=env -->
```python
INF = float("inf")

def minimax(s, depth, eval_fn, max_turn: bool):
    if depth == 0 or not s["children"]:
        return eval_fn(s)
    if max_turn:
        v = -INF
        for c in s["children"]:
            v = max(v, minimax(c, depth-1, eval_fn, False))
        return v
    else:
        v = INF
        for c in s["children"]:
            v = min(v, minimax(c, depth-1, eval_fn, True))
        return v

def alphabeta(s, depth, eval_fn, alpha=-INF, beta=INF, max_turn=True):
    if depth == 0 or not s["children"]:
        return eval_fn(s)
    if max_turn:
        v = -INF
        for c in s["children"]:
            v = max(v, alphabeta(c, depth-1, eval_fn, alpha, beta, False))
            alpha = max(alpha, v)
            if alpha >= beta:
                break
        return v
    else:
        v = INF
        for c in s["children"]:
            v = min(v, alphabeta(c, depth-1, eval_fn, alpha, beta, True))
            beta = min(beta, v)
            if alpha >= beta:
                break
        return v

leaf = lambda val: {"children": [], "val": val}
tree = {
    "children": [
        {"children": [leaf(3), leaf(12), leaf(8)]},
        {"children": [leaf(2), leaf(14)]}
    ]
}
eval_leaf = lambda s: s["val"]

print("Minimax:", minimax(tree, depth=2, eval_fn=eval_leaf, max_turn=True))
print("AlphaBeta:", alphabeta(tree, depth=2, eval_fn=eval_leaf, max_turn=True))
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-heuristicsearch-4) <!-- code-viz link -->

**Discuss:** If the right MIN's leaves were `14` then `2`, would we still prune? Why or why not?

**Do:** Run the cell and check that both algorithms print the same value. Then reorder the right leaves and predict the result.

<details><summary>Speaker notes</summary>

Have teams predict before they run and write the prediction down. Then compare prune counts for both leaf orders. Listen for students who confuse the value changing with the work changing. Make sure each team can state what stays the same across orderings and what does not.

</details>

## Horizon Effect and Better Search

- **Horizon effect:** a depth limit can hide a capture or a forced win just past the limit.
- **Quiescence search:** keep searching only the volatile positions (captures, immediate threats) until things calm down.
- **Transposition table:** remember positions already evaluated, because different move orders reach the same position.
- **Iterative deepening:** search depth 1, 2, 3, and so on. Use the best line from the last pass to order moves in the next.

**Discuss:** Why does iterative deepening cost so little extra? (Recall where most nodes sit in a tree.)

**Do:** Pick one of the four and describe a game situation where it would help.

<details><summary>Speaker notes</summary>

Give teams a minute with the hint about where nodes sit in a tree. Listen for answers that count nodes per level. For the Do, ask a few teams to describe their situation and say which technique they chose. Ask a follow-up about how the technique changes what is searched.

</details>

## Connect-4: Ordering and Evaluation

Center columns take part in more winning lines, so try them first:

```python
def order_moves(state, moves, player):
    # Heuristic: center-first, then proximity to center
    center = state.width // 2
    return sorted(moves, key=lambda m: abs(m - center))

def alphabeta_connect4(state, depth, alpha, beta, maximizing):
    if depth == 0 or state.is_terminal():
        return evaluate(state), None
    best_move = None
    if maximizing:
        value = -float("inf")
        for m in order_moves(state, state.legal_moves(), +1):
            v, _ = alphabeta_connect4(state.play(m), depth-1, alpha, beta, False)
            if v > value:
                value, best_move = v, m
            alpha = max(alpha, value)
            if alpha >= beta:  # beta cutoff
                break
        return value, best_move
    else:
        value = float("inf")
        for m in order_moves(state, state.legal_moves(), -1):
            v, _ = alphabeta_connect4(state.play(m), depth-1, alpha, beta, True)
            if v < value:
                value, best_move = v, m
            beta = min(beta, value)
            if alpha >= beta:  # alpha cutoff
                break
        return value, best_move
```

The linear evaluation, its features and the ordering experiment are in the tutorial [Minimax and Alpha-Beta Pruning](https://www.billmongan.com/Ursinus-CS477/Tutorials/MinimaxAlphaBeta).
**Discuss:** Why is center control worth so much, both for search speed and for evaluation accuracy?

**Do:** In the Colab, count nodes and prunes with center-first ordering and with random ordering at the same depth. Report the speedup.

<details><summary>Speaker notes</summary>

Circulate while teams run the counts. Check they use the same depth for both orderings. Ask teams to report speedups before you discuss why. Introduce the effective branching factor only if teams finish early. Common mistake: comparing runs at different depths.

</details>

## Check: Move Ordering

Which technique mainly **improves move ordering** for deeper alpha-beta searches?

[( )] Quiescence
[(X)] Iterative deepening with principal-variation reordering
[( )] Transposition tables
[( )] Aspiration windows

**Do:** Choose which of the two (hill climbing, minimax) you would try first on a new problem, and write your reason.

**You've succeeded when** your reason names the shape of the problem, not just which method you prefer.

<details><summary>Speaker notes</summary>

Let teams commit to an answer before you discuss it. For the Do, collect a few written reasons and ask the class to challenge them. Listen for reasons that name the problem's structure: one player or two, local improvement or an opponent. Keep this short, since it is the last slide.

</details>

## Practice and Reading

Try these after class:

1. **Plateaus:** build a grid landscape with broad flat regions. Compare standard and sideways-move hill climbing for several $k$. Report success rate and steps.
2. **Restarts:** estimate the chance of finding the global optimum as the number of restarts grows, on a function with many peaks.
3. **Minimax:** write depth-limited alpha-beta for tic-tac-toe. Count nodes under different move orderings.
4. **Evaluation:** design and test an evaluation for a Connect-4 variant. Compare minimax and alpha-beta at the same depth.
5. **Horizon:** add a quiescence search that extends only capture moves.

**Reading:**

- S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, chapters on local search and adversarial search.
- R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, for the link between evaluation and policy improvement.

<details><summary>Speaker notes</summary>

If you only do two, do the plateau exercise and the node-count comparison. They are the two that show you something you cannot get by reading.

</details>

## Reflection

Take five minutes and write one sentence for each of these.

- **Personal.** What idea from today changed how you think about a game or puzzle you play?
- **Technical.** What is one question you still have about pruning and move ordering?
- **Societal.** Who benefits and who is affected by a game-playing or bidding system?

**Do:** Post your three sentences in the team chat before you leave.

<details><summary>Speaker notes</summary>

Collect the personal line informally. The point is that the technical work connects to a system they already use and to a decision that lands on someone else.

</details>
