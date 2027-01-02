---
layout: textbook
permalink: /Tutorials/LlmsRag
title: 'CS477: Attention by Hand, a Ten-Line Tokenizer, and Nearest-Chunk Retrieval'

info:
  coursenum: CS477
  purpose: "To compute attention weights, a byte-pair tokenizer and nearest-chunk retrieval in NumPy yourself, then assemble a small RAG prompt."
  eyebrow: "Tutorial"
  numbering: false
tags:
- llms
- rag
- attention
- tokenizer
- numpy
---

## Overview

This tutorial is the worked companion to the *Transformers, LLMs, and RAG* deck. You will do four things by hand first, then in code: compute one attention cell, train a tiny tokenizer, retrieve the nearest chunk with cosine similarity, and assemble the prompt a RAG system sends. Every number below was printed by the code shown, on a fresh container.

The running example is a three-word encoder output for "the black cat" and a decoder that is about to say the Spanish word for cat. The numbers are small enough to check with a calculator.

## 1. Attention by Hand

Attention compares a **query** vector $$q$$ (what the decoder wants) with each **key** $$k_i$$ (what each encoder position offers), turns the comparisons into weights with a softmax, and takes a weighted average of the **values** $$v_i$$.

Take these keys and values in four dimensions:

$$
K = V = \begin{bmatrix} 1 & 0 & 0 & 1 \\ 0 & 1 & 0 & 1 \\ 0 & 0 & 1 & 1 \end{bmatrix}
\qquad
q = \begin{bmatrix} 0.1 & 0.2 & 2.0 & 1.0 \end{bmatrix}.
$$

Row 1 is "the", row 2 is "black", row 3 is "cat". The query has a large third coordinate, so it should attend to "cat".

**Step 1: dot products.**

$$q \cdot k_1 = 0.1(1) + 0.2(0) + 2.0(0) + 1.0(1) = 1.1$$
$$q \cdot k_2 = 0.1(0) + 0.2(1) + 2.0(0) + 1.0(1) = 1.2$$
$$q \cdot k_3 = 0.1(0) + 0.2(0) + 2.0(1) + 1.0(1) = 3.0$$

**Step 2: scale by $$\sqrt{d_k} = \sqrt{4} = 2$$.**

$$s = [0.55,\ 0.60,\ 1.50]$$

**Step 3: softmax.** With $$e^{0.55} = 1.733$$, $$e^{0.60} = 1.822$$, $$e^{1.50} = 4.482$$, the sum is $$8.037$$:

$$\alpha = \left[\tfrac{1.733}{8.037},\ \tfrac{1.822}{8.037},\ \tfrac{4.482}{8.037}\right] \approx [0.2157,\ 0.2267,\ 0.5576].$$

The weights are positive and sum to 1. About 56% of the context comes from "cat".

**Step 4: blend the values.** Since $$V$$ equals $$K$$ here:

$$
\text{context} \approx 0.2157\,k_1 + 0.2267\,k_2 + 0.5576\,k_3
= [0.2157,\ 0.2267,\ 0.5576,\ 1.0].
$$

The last coordinate is exactly 1 because every value has a 1 there, and the weights sum to 1.

### The same in code

```python
import numpy as np

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

K = np.array([[1., 0., 0., 1.],
              [0., 1., 0., 1.],
              [0., 0., 1., 1.]])
V = K.copy()
q = np.array([0.1, 0.2, 2.0, 1.0])
scores = K @ q / np.sqrt(4)
alpha = softmax(scores)
context = alpha @ V
print("raw dot products:", K @ q)
print("scaled scores:", np.round(scores, 6))
print("attention weights:", np.round(alpha, 6))
print("weight sum:", round(float(alpha.sum()), 12))
print("context vector:", np.round(context, 6))
```

```text
raw dot products: [1.1 1.2 3. ]
scaled scores: [0.55 0.6  1.5 ]
attention weights: [0.215658 0.226715 0.557628]
weight sum: 1.0
context vector: [0.215658 0.226715 0.557628 1.      ]
```

The printed weights match the hand calculation to four decimals.

**Change one thing.** Change the query to `q = np.array([1.0, 0.1, 0.1, 0.1])` and rerun. Which token now receives the most weight?

<details markdown="1">
<summary>Answer</summary>

The first coordinate now dominates every dot product, so all three scores are close and the weights spread out. Token 1 ("the") wins narrowly because its key shares the first coordinate, but no single token gets most of the mass. Run it to see the printed values; the point is that attention follows the query, not the values.
</details>

## 2. A Tokenizer You Can Build in Ten Lines

A tokenizer maps text to token ids. Byte pair encoding starts from characters and repeatedly merges the most frequent adjacent pair. Here is the whole algorithm for a tiny corpus.

```python
import re
from collections import Counter

corpus = ["low", "lower", "lowest"]
words = [list(w) for w in corpus]
vocab = sorted({c for w in corpus for c in w})
merges = []
for step in range(4):
    counts = Counter()
    for w in words:
        for i in range(len(w) - 1):
            counts[(w[i], w[i + 1])] += 1
    if not counts:
        break
    (a, b), n = counts.most_common(1)[0]
    merges.append((a, b))
    vocab.append(a + b)
    for w in words:
        out = []
        i = 0
        while i < len(w):
            if i < len(w) - 1 and w[i] == a and w[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(w[i])
                i += 1
        w[:] = out
print("vocabulary:", vocab)
print("merges:", merges)
for orig, w in zip(corpus, words):
    print(orig, "->", w)
```

```text
vocabulary: ['e', 'l', 'o', 'r', 's', 't', 'w', 'lo', 'low', 'lowe', 'lower']
merges: [('l', 'o'), ('lo', 'w'), ('low', 'e'), ('lowe', 'r')]
low -> ['low']
lower -> ['lower']
lowest -> ['lowe', 's', 't']
```

The first merge is `('l', 'o')` because `lo` appears in all three words. After four merges, "lowest" splits as `lowe s t`. The merge table *is* the vocabulary: at inference you replay the same merges longest-first on new text.

**Exercise.** Add `"lowercase"` to the corpus before the loop and report how it splits after the same four merges.

<details markdown="1">
<summary>Answer</summary>

With the original four merges applied, `"lowercase"` becomes `['lowe', 'r', 'c', 'a', 's', 'e']`: the learned pairs `lo`, `low`, `lowe` and `lower` replay in order, so `lowe` and the `r` from `lower` both fire, leaving `case` as single characters. This is why a fixed merge table can leave rare words fragmented.
</details>

## 3. Nearest Chunk Retrieval in NumPy

RAG retrieves chunks by embedding them and finding the nearest ones to the embedded question. Embeddings turn text into vectors so that related text lands nearby. Real embeddings are learned; here we use a transparent stand-in, a normalized bag-of-words vector over one fixed vocabulary, so the arithmetic is visible.

Chunks:

- refund window: "You can return an item for a refund within 30 days if you have a receipt."
- shipping time: "Orders ship within two business days from the Allentown warehouse."
- warranty: "The warranty covers manufacturing defects for one year from the delivery date."

Question: "How many days do I have to return an item?"

```python
import numpy as np, re

chunks = {
    "refund window": "You can return an item for a refund within 30 days if you have a receipt.",
    "shipping time": "Orders ship within two business days from the Allentown warehouse.",
    "warranty": "The warranty covers manufacturing defects for one year from the delivery date.",
}
stop = {"the", "a", "an", "of", "for", "in", "on", "to", "with", "and", "or",
        "is", "are", "you", "your", "we", "it"}
def terms(text):
    ts = [t[:-1] if t.endswith("s") and len(t) > 3 else t
          for t in re.findall(r"[a-z0-9]+", text.lower())]
    return [t for t in ts if t not in stop]
vocab = sorted({t for text in list(chunks.values()) +
                ["How many days do I have to return an item?"]
                for t in terms(text)})
index = {t: i for i, t in enumerate(vocab)}
def embed(text):
    v = np.zeros(len(vocab))
    for t in terms(text):
        v[index[t]] += 1.0
    return v / np.linalg.norm(v)
qv = embed("How many days do I have to return an item?")
for name, text in chunks.items():
    print(f"{name:14s} cosine={float(qv @ embed(text)):.6f}")
best = max(chunks, key=lambda n: float(qv @ embed(chunks[n])))
print("nearest chunk:", best)
```

```text
refund window  cosine=0.447214
shipping time  cosine=0.117851
warranty       cosine=0.000000
nearest chunk: refund window
```

The refund chunk shares `days`, `return` and `item` with the question, so its cosine is highest. The shipping chunk shares only `days`, and the warranty chunk shares nothing in this vocabulary.

**Exercise.** Add a fourth chunk, `"returns by mail: You can mail a return within 14 days."`, and rerun. Which chunk is nearest now?

<details markdown="1">
<summary>Answer</summary>

The new chunk shares `days` and `return` (after the same plural stemming), so its cosine with the question rises above the original refund chunk. Because the question says "return an item" and the new chunk says "mail a return", a real learned embedding might rank either first depending on its training data. That ambiguity is a good reason to retrieve more than one chunk and let the generator see both.
</details>

## 4. Assembling the Prompt

Retrieval is only half of RAG. The retrieved chunk goes into a prompt, and the model answers from it. Here is the smallest honest assembly:

```python
question = "How many days do I have to return an item?"
prompt = ("Answer the question using only the context below.\n\n"
          f"Context:\n{chunks[best]}\n\n"
          f"Question: {question}\n"
          "Answer:")
print(prompt)
```

```text
Answer the question using only the context below.

Context:
You can return an item for a refund within 30 days if you have a receipt.

Question: How many days do I have to return an item?
Answer:
```

Read the prompt as a contract. The instruction says to use only the context; the context carries the fact; the question names what to extract. When a RAG answer is wrong, check the pipeline in order: was the right chunk retrieved, did the prompt include it, did the model follow the instruction, and was the source itself correct?

## Try One More Thing

Replace the bag-of-words embedding with a random unit vector per term, seeded with `np.random.default_rng(0)`, and rerun Section 3. What happens to the ranking? Why does retrieval need *learned* embeddings rather than arbitrary ones?

<details markdown="1">
<summary>Answer</summary>

With random vectors the cosine scores become near zero and effectively random, so the nearest chunk carries no relation to the question. Learned embeddings place texts with similar meaning close together, which is what makes the nearest-neighbor step meaningful. The toy bag-of-words worked only because it shared actual words with the question.
</details>
