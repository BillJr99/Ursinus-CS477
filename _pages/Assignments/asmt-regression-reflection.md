---
layout: textbook
permalink: Assignments/RegressionReflection
title: "Optional Practice: Regression Reflection"

info:
  purpose: "To read your own regression run and say where it overfits or underfits, what regularization and normalization changed, and what you would try next."
  goals:
    - Read a train and test gap and name the bias or variance behind it.
    - Connect a regularization or normalization change to a plot or number from your own run.
    - Propose a next experiment and say what it would show.
tags:
  - regression
---

> **Optional practice.** This page is optional: it is not graded and not handed in. Work it to check your own understanding.

> **Workload:** about 1 hour (estimate).

## What to Do

This practice goes with the regression assignment. Have your notebook and report open, and answer the reflection prompt against your own plots and numbers.

In your report, answer: where did your models overfit or underfit, what did regularization and normalization change, and what would you try next? Point at your own plots and numbers.

*You should see:* a sentence naming where the test error turns, and a next experiment with a reason.

## How to Work It

1. Find the lambda-versus-RMSE plot from the assignment. Name the lambda where the test error is lowest, and say what happens on each side of it.
2. Compare the train and test RMSE at that lambda. A large gap says variance; a large error on both says bias.
3. Look at the Lasso coefficients as lambda grows. Say which coefficients shrink to zero first and what that tells you about the features.
4. Compare the scaled and unscaled logistic fits. Say what scaling changed in the metrics and the coefficients.
5. Write one paragraph that answers the prompt with your numbers, and one more that proposes the next thing you would try.

<details><summary>Speaker notes</summary>

The point is the habit of reading a result, not a particular answer. Accept any claim that points at the student's own plot or number. Push back when a student says "it overfit" without naming the gap or the lambda where the test error turns.
</details>
