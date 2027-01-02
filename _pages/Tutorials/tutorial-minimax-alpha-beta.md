---
layout: textbook
permalink: /Tutorials/MinimaxAlphaBeta
title: "CS477: Minimax and Alpha-Beta Pruning by Hand"

info:
  coursenum: CS477
  eyebrow: "Tutorial"
  numbering: false
  objectives:
    - "Computed the minimax value of a small game tree by hand"
    - "Traced alpha-beta pruning and named the leaf it skips and why skipping is safe"
    - "Ran minimax and alpha-beta in Python and confirmed they return the same value"
    - "Reordered the leaves and predicted whether the pruning changes"

tags:
  - search
  - games
  - assignment-companion
---

## Learning Goals

By the end of this page you can evaluate a small game tree with minimax, prune it with alpha-beta, and say why
pruning never changes the root value. The class deck argues the model; this page works the tree.

## The tree

```
              MAX
            /     \
         MIN       MIN
       /  |  \   /  |  \
      5   2   9  1   7   3
```

MAX wants the largest value, MIN the smallest. Work from the leaves up.

At the left MIN: $$\min(5, 2, 9) = 2$$. At the right MIN: $$\min(1, 7, 3) = 1$$. At the root:
$$\max(2, 1) = 2$$. The minimax value is **2**.

## Alpha-beta pruning

Keep two bounds: $$\alpha$$, the best value MAX already has on this path, and $$\beta$$, the best value MIN
already has. If $$\alpha \ge \beta$$, the rest of this node cannot change the choice above it, so skip it.

Start at the root with $$\alpha = -\infty$$, $$\beta = +\infty$$.

1. **Left MIN** returns 2. The root raises $$\alpha = \max(-\infty, 2) = 2$$.
2. **Right MIN**: look at its first leaf, 1. MIN lowers $$\beta = \min(+\infty, 1) = 1$$.
3. Now $$\alpha = 2 \ge \beta = 1$$, so skip the remaining leaves **7** and **3**.
4. The root returns $$\max(2, 1) = 2$$, the same value as minimax.

The skip is safe because the right MIN can never return more than 1. MAX already has 2 from the left branch, so
the right branch cannot win no matter what the skipped leaves hold.

## The same in Python

```python
INF = float("inf")

def minimax(node, depth, max_turn):
    if depth == 0 or not node["children"]:
        return node["val"]
    if max_turn:
        return max(minimax(c, depth - 1, False) for c in node["children"])
    return min(minimax(c, depth - 1, True) for c in node["children"])

def alphabeta(node, depth, alpha, beta, max_turn):
    if depth == 0 or not node["children"]:
        return node["val"]
    if max_turn:
        value = -INF
        for c in node["children"]:
            value = max(value, alphabeta(c, depth - 1, alpha, beta, False))
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return value
    value = INF
    for c in node["children"]:
        value = min(value, alphabeta(c, depth - 1, alpha, beta, True))
        beta = min(beta, value)
        if alpha >= beta:
            break
    return value

def leaf(v):
    return {"children": [], "val": v}

tree = {"children": [
    {"children": [leaf(5), leaf(2), leaf(9)]},
    {"children": [leaf(1), leaf(7), leaf(3)]},
]}

print("Minimax:", minimax(tree, 2, True))
print("Alpha-beta:", alphabeta(tree, 2, -INF, INF, True))
```

Output:

```
Minimax: 2
Alpha-beta: 2
```

With perfect move ordering, alpha-beta examines about the square root of the nodes minimax does. With bad
ordering it degrades to plain minimax, so move ordering matters.

## A Connect-4 evaluation

A real game is too deep to search to the end, so stop at a fixed depth and score the position with a fast linear
evaluation. For Connect-4, count open twos and threes, center control and the opponent's threats:

$$
\text{eval}(s)=w_1\,\Phi_\text{two}(s)+w_2\,\Phi_\text{three}(s)+w_3\,\Phi_\text{center}(s)-w_4\,\Phi_\text{oppThreat}(s).
$$

Check for four in a row first and return $$\pm\infty$$ at a win or loss. To help pruning, try immediate threats, forced
wins and center columns first.

**Do:** In the Connect-4 notebook, count the positions the search scores with center-first ordering and with random
ordering at the same depth. The root value should be the same in both runs; only the count should change.

## You've succeeded when

- You can compute the minimax value of the tree and name the two leaves alpha-beta skips.
- You can state the cutoff condition in your own words.
- You can say why the skipped leaves cannot change the root value.

## Try this

- Reorder the right MIN's leaves as 3, 7, 1. Does alpha-beta still skip anything? What
  is the root value?
- Change the right MIN's first leaf from 1 to 4. Does pruning still happen? Why?

## Links

- [Heuristic Search class deck]({{ site.lia_viewer_url }}{{ site.raw_pages_url }}Activities/liascript-heuristicsearch.md).
- [Minimax notebook](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/Minimax_Tutorial.ipynb).
- [Connect-4 alpha-beta notebook](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/Connect4_Minimax_AlphaBeta_From_Scratch.ipynb).
