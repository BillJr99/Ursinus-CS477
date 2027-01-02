---
layout: textbook
permalink: /Tutorials/LlmsRag
title: "CS477: Embeddings, Attention and a Tiny RAG"

info:
  coursenum: CS477
  eyebrow: "Tutorial"
  numbering: false
  objectives:
    - "Do embedding analogy arithmetic by hand with a small vector space"
    - "Compute attention weights and the context vector by hand"
    - "Retrieve one chunk for a question with cosine similarity and say where the answer comes from"

tags:
  - large-language-models
  - retrieval
---

# Tutorial: Embeddings, Attention and a Tiny RAG

## Learning Goals

This tutorial supports the [LLM class deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-llms.md) and the [final project](https://www.billmongan.com/Ursinus-CS477/Projects/Project). Work through it after class. By the end you can compute an analogy, an attention step and one retrieval decision by hand, then reproduce all three in code.

## Embedding Arithmetic, By Hand

Take four words in a toy two-dimensional space:

$$\text{cat}=(0.8,0.9),\quad \text{kitten}=(0.7,0.8),\quad \text{dog}=(0.2,0.9),\quad \text{puppy}=(0.1,0.8).$$

Ask the question "cat is to kitten as dog is to what?" Compute $\text{cat}+\text{puppy}-\text{dog}$:

$$(0.8+0.1-0.2,\;0.9+0.8-0.9)=(0.7,0.8),$$

which is exactly `kitten`. The offsets match because the "young animal" direction is the same for both species. Cosine similarity to the candidates confirms it:

$$\cos(\text{kitten})=1.0,\qquad \cos(\text{dog})=0.878.$$

<details markdown="1">
<summary>Check</summary>

The cosine divides the dot product by the lengths of both vectors, so a long vector cannot win just by being long.

</details>

## Attention, By Hand

Three key/value rows and one query, all in four dimensions:

$$
K=V=\begin{bmatrix}1&0&1&0\\0&1&1&0\\1&1&0&0\end{bmatrix},\qquad
q=(1,0,1,0).
$$

Scores are $s_i = k_i\cdot q/\sqrt{4}$:

$$s_1=1.0,\quad s_2=0.5,\quad s_3=0.5.$$

Softmax over the scores gives the attention weights:

$$\alpha = \frac{e^{1},e^{0.5},e^{0.5}}{e^{1}+e^{0.5}+e^{0.5}}=(0.4519,0.2741,0.2741).$$

The context vector is the weighted sum of the values:

$$c=(0.7259,0.5481,0.7259,0).$$

## Retrieval, By Hand and in Code

A tiny document store holds three chunks with two-dimensional embeddings. For the question "what does the cat do?", compare its embedding $(0.85,0.75)$ with each chunk using cosine similarity and take the best one.

```python
import numpy as np

emb = {"cat": np.array([0.8, 0.9]), "kitten": np.array([0.7, 0.8]),
       "dog": np.array([0.2, 0.9]), "puppy": np.array([0.1, 0.8])}
ana = emb["cat"] + emb["puppy"] - emb["dog"]
sims = {w: float(emb[w] @ ana / (np.linalg.norm(emb[w]) * np.linalg.norm(ana)))
        for w in ("kitten", "dog")}
print("analogy closest:", max(sims, key=sims.get), {k: round(v, 3) for k, v in sims.items()})

K = V = np.array([[1., 0., 1., 0.],
                  [0., 1., 1., 0.],
                  [1., 1., 0., 0.]])
q = np.array([1., 0., 1., 0.])
scores = K @ q / np.sqrt(4)
e = np.exp(scores - scores.max())
w = e / e.sum()
print("attention weights:", np.round(w, 4), "context:", np.round(w @ V, 4))

chunks = {"ch1": "cats purr", "ch2": "dogs bark", "ch3": "birds fly"}
cemb = {"ch1": np.array([0.9, 0.8]), "ch2": np.array([0.2, 0.9]), "ch3": np.array([0.8, 0.1])}
query = np.array([0.85, 0.75])
cs = {k: float(v @ query / (np.linalg.norm(v) * np.linalg.norm(query))) for k, v in cemb.items()}
best = max(cs, key=cs.get)
print("retrieval sims:", {k: round(s, 3) for k, s in cs.items()}, "best:", best, chunks[best])
```

Run it once. You should see something like:

```text
analogy closest: kitten {'kitten': 1.0, 'dog': 0.878}
attention weights: [0.4519 0.2741 0.2741] context: [0.7259 0.5481 0.7259 0.    ]
retrieval sims: {'ch1': 1.0, 'ch2': 0.809, 'ch3': 0.826} best: ch1 cats purr
```

## Try a Small Change

Change the query to `(0.1, 0.85)` and run again. Which chunk wins now, and which prompt would you build from it?

<details markdown="1">
<summary>What to look for</summary>

The winning chunk changes with the question, not with the answer stored elsewhere. If the top chunk is only weakly related, the generated answer inherits that weakness; that is why a RAG pipeline usually retrieves the top few chunks and cites them.

</details>

## Where This Goes

The [final project](https://www.billmongan.com/Ursinus-CS477/Projects/Project) suggests a RAG extension. This page's retrieval loop is the smallest honest version of that pipeline: embed, compare, retrieve, cite.
