---
layout: textbook
permalink: /Tutorials/Minimax
title: "CS477: Minimax and Alpha-Beta Pruning"

info:
  coursenum: CS477
  eyebrow: "Tutorial"
  numbering: false

tags:
  - search
  - games
---

A two-player game is a tree: MAX picks a move, MIN picks a reply, and the value of a position is the best outcome the player to move can force. **Minimax** reads that tree bottom up. **Alpha-beta pruning** skips the branches that cannot change the answer.

## Minimax by Hand

Take the small tree below. MAX moves first, MIN replies, and the leaves are scores from MAX's side.

```text
        MAX
       /    \
      3      MIN
            / | \
           5  12  8
```

MIN chooses the smallest of its three leaves, so the right branch is worth `min(5, 12, 8) = 5`. MAX compares the left leaf `3` with the right branch `5` and takes `5`. The minimax value of the root is `5`, and MAX's best first move is the right one.

Work it again with the leaves `3`, `5`, `12`, `8` replaced by `3`, `9`, `12`, `8`. The right branch is now `min(9, 12, 8) = 8`, so MAX takes `8`. The value moved because one leaf moved, even though the tree shape did not.

## Alpha-Beta Pruning

Keep two bounds while searching: $$\alpha$$, the best value MAX can already get on this path, and $$\beta$$, the best MIN can already get. If a node cannot change the choice above it, skip its remaining children.

```text
function ALPHABETA(s, depth, eval, alpha=-inf, beta=+inf):
    if TERMINAL(s) or depth = 0: return eval(s)
    if P(s) = MAX:
        value := -inf
        for a in ORDERED(A(s)):
            value := max(value, ALPHABETA(T(s,a), depth-1, eval, alpha, beta))
            alpha := max(alpha, value)
            if alpha >= beta: break      # beta cutoff
        return value
    else:
        value := +inf
        for a in ORDERED(A(s)):
            value := min(value, ALPHABETA(T(s,a), depth-1, eval, alpha, beta))
            beta := min(beta, value)
            if alpha >= beta: break      # alpha cutoff
        return value
```

Pruning never changes the root's value, because a pruned branch cannot affect it. With perfect move ordering the time drops from $$O(b^d)$$ to $$O(b^{d/2})$$. Space stays $$O(d)$$. With bad ordering, you get plain minimax.

**Do:** Write the two cutoff conditions in your own words. Then trace the pseudocode on the tree above and mark the leaf it never visits.

## The Same Search in Code

The recursive function below is the pseudocode. It returns the value of the position and the number of leaves it actually scored.

```python
def alphabeta(node, depth, alpha, beta, maximizing):
    if depth == 0 or node.is_terminal():
        return node.value, 1
    if maximizing:
        best, leaves = -float("inf"), 0
        for child in node.children:
            value, seen = alphabeta(child, depth - 1, alpha, beta, False)
            best = max(best, value)
            alpha = max(alpha, best)
            leaves += seen
            if alpha >= beta:
                break
        return best, leaves
    best, leaves = float("inf"), 0
    for child in node.children:
        value, seen = alphabeta(child, depth - 1, alpha, beta, True)
        best = min(best, value)
        beta = min(beta, best)
        leaves += seen
        if alpha >= beta:
            break
    return best, leaves
```

Run it on the tree above, then on the same tree with the leaves in a different order. The value is the same; the leaf count changes.

## The Connect-4 Evaluation

A fast linear evaluation, using counts of open twos and threes, center control and the opponent's threats:

$$
\text{eval}(s)=w_1\,\Phi_\text{two}(s)+w_2\,\Phi_\text{three}(s)+w_3\,\Phi_\text{center}(s)-w_4\,\Phi_\text{oppThreat}(s).
$$

Check for four in a row first and return $$\pm\infty$$ at a win or loss. Other orderings to try first: immediate threats and forced wins.

**Do:** Count the leaves the code scores with center-first ordering and with random ordering at the same depth. Report the speedup.

## Try a Small Change

Change the move ordering in the code from left to right, to best-first by the static evaluation, and to random. For each, record the value and the number of leaves scored. The value should not change; the leaf count should. If it does change, the pruning is cutting a branch that mattered, and the ordering assumption is broken.

**You've succeeded when** you can say why the value never changes while the leaf count does, and you have one ordering that scores fewer leaves than another on the same tree.
