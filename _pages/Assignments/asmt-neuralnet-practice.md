---
layout: assignment
permalink: Assignments/NeuralNetPractice
title: "Optional Practice: Your Own Neural Network"

info:
  points: 0
  goals:
    - Design, train and evaluate a neural network on a dataset of your own.
    - Report the choices you made and the results you saw, with numbers.
  purpose: "Optional practice with the neural networks assignment: choose a dataset and a model, train it, and report how you trained it and what you saw."
tags:
  - ai
---

## Optional practice: your own network

This page is the optional final stage of [the neural networks assignment]({{ site.baseurl }}/Assignments/NeuralNet). It is worth 0 points and has no due date. Read [the neural networks tutorial]({{ site.baseurl }}/Tutorials/NeuralNetworks) and the assignment's starter notebook first.

Pick or make a dataset, and train a neural network from scratch, with scikit-learn, or with TensorFlow. Write a report that says how you chose hyperparameters, how many layers and neurons you used, how you split the data, how you evaluated the model, and your training and testing results.

**You should see:** a training and a testing metric on data the model never trained on, and a comparison with at least one baseline.

## Tips

- Use the starter notebook's `Linear`, `relu`, `tanh` and `MLP` classes, or build with a library and compare the two.
- Fix every random seed, and write down your software versions so a reader can rerun it.
- Plot the training curve and the held-out metric over epochs.
- Compare against at least one simple baseline, such as predicting the mean or the majority class.
