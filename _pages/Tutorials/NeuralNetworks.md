---
layout: textbook
permalink: /Tutorials/NeuralNetworks
title: "CS477: Backpropagation By Hand and in Code"

info:
  coursenum: CS477
  eyebrow: "Tutorial"
  numbering: false
  objectives:
    - "Derive the gradients of a one-hidden-unit network by hand from the chain rule"
    - "Check those gradients with a finite-difference approximation"
    - "Train a small sigmoid network on the OR function and read its predictions"

tags:
  - deep-learning
  - neural-networks
---


## Learning Goals

This tutorial supports the [neural networks class deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-neuralnets.md) and the [neural network assignment](https://www.billmongan.com/Ursinus-CS477/Assignments/NeuralNet). Work through it after class. By the end you can differentiate a small network by hand, verify it numerically, and train a network on data that is not the assignment's data.

The hand calculation uses the squared error with a factor of $$\tfrac12$$, so the 2 from the derivative cancels. The code below and the assignment use the plain mean squared error, without that factor.

## One Neuron, By Hand

Take one input $$x$$, one hidden unit with weight $$w$$ and bias $$b$$, and an output with weight $$v$$ and bias $$c$$:

$$z = wx + b,\qquad h = \tanh(z),\qquad \hat y = vh + c,\qquad L = \tfrac12(y-\hat y)^2.$$

Use $$x=1$$, $$y=3$$, $$w=0.5$$, $$b=0.2$$, $$v=-1$$, $$c=0.4$$. The forward pass gives:

$$z = 0.7,\quad h = 0.6044,\quad \hat y = -0.2044,\quad L = \tfrac12(-3.2044)^2 = 5.1340.$$

Now the chain rule, one factor at a time:

$$\frac{\partial L}{\partial \hat y} = \hat y - y = -3.2044,\qquad
\frac{\partial L}{\partial z} = (\hat y-y)\,v\,(1-\tanh^2 z) = (-3.2044)(-1)(0.6347) = 2.0339,$$

$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial z}\,x = 2.0339.$$

A finite difference with $$\epsilon = 10^{-6}$$ measures the same slope directly:

$$\frac{L(w+\epsilon)-L(w-\epsilon)}{2\epsilon} = 2.0339.$$

<details markdown="1">
<summary>Checks</summary>

- With $$v = 1$$ instead of $$-1$$, the prediction becomes $$1.0044$$ and $$\partial L/\partial w = (-1.9956)(1)(0.6347) = -1.2667$$. Both the sign and the size change, because $$v$$ also changes the error.
- At $$z=0$$, $$\tanh'(0)=1$$, so the activation passes the full upstream signal through.

</details>

## The Same Idea in Code

This network learns the OR function, which is not the assignment's dataset:

```python
import numpy as np
np.random.seed(0)

X = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
Y = np.array([[0.], [1.], [1.], [1.]])

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

W1 = np.random.randn(2, 3) * 0.5
b1 = np.zeros((1, 3))
W2 = np.random.randn(3, 1) * 0.5
b2 = np.zeros((1, 1))
lr = 0.5

for epoch in range(3001):
    z1 = X @ W1 + b1
    a1 = sigmoid(z1)
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)
    loss = np.mean((a2 - Y) ** 2)

    da2 = 2 * (a2 - Y) / len(X)
    dz2 = da2 * a2 * (1 - a2)
    dW2 = a1.T @ dz2
    db2 = dz2.sum(axis=0, keepdims=True)
    da1 = dz2 @ W2.T
    dz1 = da1 * a1 * (1 - a1)
    dW1 = X.T @ dz1
    db1 = dz1.sum(axis=0, keepdims=True)

    W2 -= lr * dW2; b2 -= lr * db2
    W1 -= lr * dW1; b1 -= lr * db1

    if epoch % 1000 == 0:
        print(f"epoch {epoch} loss {loss:.4f}")
print("predictions:", np.round(a2, 3).ravel())
```

Run it once. You should see something like:

```text
epoch 0 loss 0.2106
epoch 1000 loss 0.0044
epoch 2000 loss 0.0015
epoch 3000 loss 0.0008
predictions: [0.043 0.972 0.975 0.996]
```

The loss falls by two orders of magnitude, and each row is classified correctly against a threshold of 0.5.

## Try a Small Change

Change the hidden width from 3 to 1 and run again. What happens to the loss curve, and why?

<details markdown="1">
<summary>What to look for</summary>

With one hidden unit the network still fits OR because OR is linearly separable, but the fit is slower or worse depending on initialization. With XOR (change the targets to `[0, 1, 1, 0]`) one hidden unit cannot solve it at all, which is the point of the class deck's nonlinearity slide.

</details>

## Where This Goes

The [neural network assignment](https://www.billmongan.com/Ursinus-CS477/Assignments/NeuralNet) asks you to fill in a `Linear` layer and an `MLP`, then checks the gradients with finite differences. Keep this page's scalar derivation next to you while you write `backward`.
