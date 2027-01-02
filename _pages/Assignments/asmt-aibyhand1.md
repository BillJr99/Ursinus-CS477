---
layout: textbook
permalink: Assignments/AIByHand1
title: "Written Assignment: AI By Hand - Part 1"

info:
  purpose: "To see how search, logic and probability algorithms really work by doing them on paper first, and then to check each one with a short Python program."
  goals:
    - Practice manual calculations of fundamental AI algorithms.
    - Reinforce conceptual understanding of search, logic, and probabilistic reasoning through worked examples.
    - Translate hand-computed procedures into Python code to verify correctness.
tags:
  - ai
---

> **Optional practice.** This page is optional: it is not graded and not handed in. Work it to check your own understanding.

## What to Do

You will work four problems from the *AI by Hand* book twice: on paper, then in Python. The code checks the paper, and the paper explains the code.

1. Open [AI by Hand - Vol 1](https://www.scribd.com/document/726922630/AI-by-Hand-Vol-1) and find your problems: [Problem I](https://lnkd.in/gbsADceh), [Problem II](https://lnkd.in/gd6pwcKm), [Problem III](https://lnkd.in/gWdyydnd) and [Problem IV](https://lnkd.in/gwES9nhp).
2. Start with Problem I. Work it on paper, show every step, label each intermediate value, and mark the final answer.
3. Write Python that takes the same steps and prints the same intermediate values. The program has to compute the answer, so do not type the book's answer into it.
4. Print your hand values next to the code values. If they differ, find out why. Here is a pattern to start from:

   ```python
   import numpy as np

   hand = np.array([0.5, 0.25, 0.25])      # values copied from your paper work
   computed = np.array([0.5, 0.25, 0.25])  # values your program printed
   print("match:", np.allclose(hand, computed))
   ```

5. Repeat steps 2 to 4 for Problems II, III and IV.
6. Write a report of about 1 to 2 pages: an introduction (what each problem covers), a walkthrough (what you did and why it works), the verification, and a reflection on the questions below.

## Self-Check

- [ ] Every step of every problem is on paper, with the final answer marked.
- [ ] My code computes each answer, and I compared it with my hand values.
- [ ] The ZIP holds only the scans, the code and the report.

## Reflection

In your report, answer:

- What surprised you most about computing these algorithms by hand?
- Did writing the code help you understand the math? Why or why not?
- What might small hand calculations tell you about large models such as Transformers?
- How can simulating AI systems by hand help us think about fairness, bias and transparency?
