---
layout: textbook
permalink: Assignments/XOREstimator
title: "Assignment: XOR Formula Estimator (Step-by-Step Tutorial)"

info:
  goals:
    - Understand why XOR is not linearly separable and how a small neural net solves it.
    - Read weights/biases from an interactive model (TensorFlow Playground) to derive an explicit formula.
    - Fit a linear estimator to XOR, evaluate failure modes, and reason about feature engineering.
  purpose: "To see why a linear model cannot learn XOR, how a small neural network does, and how adding one nonlinear feature lets a linear model solve it."
  concepts:
    - "Neural networks work by applying linear perceptrons in series, with a nonlinear activation function."
    - "Nonlinear relationships cannot be modeled by linear perceptrons alone."
    - "One can create nonlinear features as inputs to a neural network that map linearly to the outputs for linear classifications.  This feature engineering enables one to have better control over the input features to a neural network, and to better understand the underlying model."
  tasks:  
    - "Run a neural network on the XOR truth table using TensorFlow playground to observe the model formula weights."
    - "Interpret the neural network weights as a closed-form equation relating the inputs to the outputs via the computed weights and biases."
    - "Attempt to train a linear classifier on the XOR dataset (which is not possible), and add a nonlinear activation function to improve classification."
    - "Create a higher-dimension feature and use that to classify the data using linear classifiers only."
tags:
  - ai
---

> **Optional practice.** This page is optional: it is not graded and not handed in. Work it to check your own understanding.

> **Workload:** about 3 to 5 hours (estimate).

## What to Do

In this tutorial a tiny neural network learns the **exclusive OR (XOR)** function, and you read its weights to see how. XOR is true (1) when exactly one input is true:

| <span>\\(A_1\\)</span> | <span>\\(A_2\\)</span> | <span>\\(Z = A_1 \oplus A_2\\)</span> |
|:---:|:---:|:---:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

No single straight line separates the 1s from the 0s, so XOR is **not linearly separable**. That is why it takes a hidden layer, or a new feature, to solve it. You will do three things: read the weights of a trained network (no coding), turn them into a formula, and fit a linear model in code.

### Stage 1: TensorFlow Playground

1. Open the [XOR preset in TensorFlow Playground](https://playground.tensorflow.org/#activation=tanh&batchSize=10&dataset=xor&regDataset=reg-plane&learningRate=0.03&regularizationRate=0&noise=0&networkShape=2&seed=0.40997&showTestData=false&discretize=false&percTrainData=50&x=true&y=true&xTimesY=false&xSquared=false&ySquared=false&cosX=false&sinX=false&cosY=false&sinY=false&collectStats=false&problem=classification&initZero=false&hideText=false).
2. Click **Play** and let it train until the loss levels off (or accuracy is above 0.95). Then **pause**.
3. Click each hidden neuron and record its incoming weights and its bias:
   <span>\\(h_j = \tanh(w_{j1} A_1 + w_{j2} A_2 + b_j)\\)</span>.
4. Click the output neuron and record its weights from the hidden neurons and its bias:
   <span>\\(\hat{Z} = \sigma\big(\sum_j v_j h_j + c\big)\\)</span>.
5. Sketch the decision regions. Which hidden neurons carve out which quadrants, and how does the output combine them?
6. **Checkpoint:** write the numeric formula with your own values for <span>\\(w_{j1}, w_{j2}, b_j, v_j, c\\)</span>. Then explain in your own words how two perpendicular hidden hyperplanes make XOR possible.

**You should see:** both hidden neurons settled with clear orientations and the output combining them into a curved boundary.

### Stage 2: From weights to a formula

1. Use your recorded values to compute <span>\\(h_j\\)</span> for the four inputs <span>\\((0,0), (0,1), (1,0), (1,1)\\)</span>.
2. Compute <span>\\(\hat{Z}\\)</span> for each input and threshold at 0.5. Confirm the network gives XOR.
3. Optional: replace tanh with its sign to see geometrically that the hidden neurons make two half-planes whose combination is XOR.
4. **Deliverable:** your formula with the numbers filled in, and a table of the four evaluations.

**You should see:** all four outputs on the correct side of the 0.5 threshold.

### Stage 3: A linear estimator on XOR

Now fit the linear model <span>\\(\hat{Z} = w_1 A_1 + w_2 A_2 + b\\)</span> to the truth table.

1. Set up the data.

```python
import numpy as np

# Truth table (A1, A2) -> Z = XOR(A1, A2)
X_tt = np.array([
    [0., 0.],
    [0., 1.],
    [1., 0.],
    [1., 1.],
], dtype=np.float64)
Z_tt = np.array([0., 1., 1., 0.], dtype=np.float64)
```

{:start="2"}
2. Fit the model by gradient descent on the mean squared error, and run it.

```python
# Initialize parameters
rng = np.random.default_rng(0)
w = rng.normal(size=(2,))
b = rng.normal()

# Training hyperparameters
lr = 0.1
steps = 2000

for t in range(steps):
    # forward
    yhat = X_tt @ w + b                   # (4,)
    err = yhat - Z_tt
    loss = np.mean(err**2)

    # backward (d/dw MSE): 2/N X^T (yhat - y)
    grad_w = 2.0/len(X_tt) * (X_tt.T @ err)
    grad_b = 2.0/len(X_tt) * err.sum()

    # update
    w -= lr * grad_w
    b -= lr * grad_b

print({"w": w, "b": b, "loss": loss})
print(f"Linear formula: Z_hat = {w[0]:.3f}*A1 + {w[1]:.3f}*A2 + {b:.3f}")
```

{:start="3"}
3. **Checkpoint:** does the linear model reach zero error on the four points? Why or why not? How could you change the code to do better?

   **You should see:** a loss near 0.25 and weights near 0, not zero error.
4. Revise the model to use two layers and a ReLU activation. What happens?
5. Compute two accuracies. The **generalization accuracy** uses new random test points. The **self-consistency accuracy** feeds the truth-table inputs through your own Playground network, so fill in the function with your weights from Stage 1.

```python
# 1) Accuracy on random test points
num_tests = 200
X_test = np.stack([rng.integers(0, 2, size=num_tests), rng.integers(0, 2, size=num_tests)], axis=1).astype(float)
Z_true = (X_test[:,0] != X_test[:,1]).astype(float)
Z_lin = (X_test @ w + b >= 0.5).astype(float)
acc_lin_random = (Z_lin == Z_true).mean()
print("Linear accuracy on random XOR test points:", acc_lin_random)

# 2) Accuracy of the trained neural net on the original truth table
# (You will manually enter the neural net’s formula from Stage 2 into a function.)

def neural_net_playground_predict(A1, A2):
    # TODO: Replace the placeholders with your recorded weights from Stage 1.
    # Example with H hidden units, tanh in hidden, sigmoid at output.
    # h_j = tanh(wj1*A1 + wj2*A2 + bj); Z_hat = sigmoid(sum_j vj*h_j + c)
    # Fill: wj1, wj2, bj, vj, c using your Playground values.
    raise NotImplementedError

# Evaluate on the four truth-table points
from math import isclose
sig_neural_net = []
for a1, a2, z in zip(X_tt[:,0], X_tt[:,1], Z_tt):
    # TODO: zhat = neural_net_playground_predict(a1, a2)
    # TODO: sig_neural_net.append( (zhat >= 0.5) == (z == 1.0) )
    pass

# TODO: acc_neural_net_truth = np.mean(sig_neural_net)
# print("neural net accuracy on original truth-table inputs:", acc_neural_net_truth)
```

{:start="6"}
6. In your report, answer: why compute **both** accuracies? What could it mean if the linear model scores high on random points but your network scores low on the truth table, or the reverse? Think about overfitting, the 0.5 threshold, and numerical quirks. If the two models disagree, which do you trust for XOR, and why?

### Stage 4: Make a linear model work with a new feature

A new feature can lift the data into a space where a line does work. Add the interaction <span>\\(A_1 \cdot A_2\\)</span>, so the model sees <span>\\(X_{\text{aug}} = (A_1,\; A_2,\; A_1 A_2)\\)</span>. The product is 1 only when both inputs are 1, which is the case a line in the original plane cannot tell apart.

1. Run the augmented fit.

```python
# Concatenate (np.c_) a column to the end of the X_tt truth table
# This will be a new data feature: the product of X_tt[0] and X_tt[1]
X_aug = np.c_[X_tt, (X_tt[:,0]*X_tt[:,1])]

# Re-fit linear model on augmented features
w = rng.normal(size=(3,))
b = rng.normal()
for t in range(2000):
    yhat = X_aug @ w + b
    err = yhat - Z_tt
    grad_w = 2.0/len(X_aug) * (X_aug.T @ err)
    grad_b = 2.0/len(X_aug) * err.sum()
    w -= 0.1 * grad_w
    b -= 0.1 * grad_b

pred = (X_aug @ w + b >= 0.5).astype(float)
print("Augmented-linear accuracy on XOR truth table:", (pred == Z_tt).mean())
print(f"Augmented formula: Z_hat = {w[0]:.3f}*A1 + {w[1]:.3f}*A2 + {w[2]:.3f}*(A1*A2) + {b:.3f}")
```

**You should see:** accuracy 1.0 on the four truth-table points.

{:start="2"}
2. The model has the form `b + w1 * x1 + w2 * x2 + w3 * x3`, where `x3 = x1 * x2`. What might `b` and each `wi` be? You may round to the nearest integer: values of 0.5 or above become 1, and smaller values become 0.
3. **Reflection:** with the hand-made feature, XOR is linearly solvable, but only because we already knew which feature to add. A neural network builds its own features in its hidden layer. In Stage 1 the tanh neurons made new features out of <span>\\(A_1\\)</span> and <span>\\(A_2\\)</span>. What does this say about representation versus learning? How does the network learn features that make XOR linearly solvable at its output layer, and how does that differ from the features we give it?
## Self-Check

- [ ] Your recorded weights reproduce the network's output for all four inputs.
- [ ] Your answers explain, in your own words, why a line fails and what the new feature changes.
- [ ] The code runs top to bottom, and the ZIP holds only the required items.
