---
layout: assignment
permalink: Assignments/NeuralNet
title: "Assignment: Implementing a Neural Network"

info:
  points: 100
  goals:
    - Build intuition for forward pass, loss, gradients, and backpropagation by implementing networks from scratch.
    - Progress from a fully-worked linear estimator to partially scaffolded implementations (multilayer, nonlinear, credit score weights, MNIST).
    - Explain each coding step in your own words and validate results with small tests/plots.
  purpose: "You build neural networks from first principles: the forward pass, loss, gradients and backpropagation. You go from a linear model to nonlinear networks, interpret weights on a credit score dataset, and train a digit classifier with softmax and cross-entropy."
  concepts:
    - Forward pass for linear and multilayer models
    - Mean Squared Error (MSE) and residuals
    - Parameter gradients and update rules (SGD)
    - Backpropagation and the chain rule
    - Composition of linear layers (and why a composition of linear layers is still linear)
    - Activation functions (ReLU, tanh) and their derivatives
    - Xavier/Glorot initialization intuition
    - Gradient checking by finite differences (sanity checks)
    - "Model architecture: Linear layer abstraction (W, b; dW, db)"
    - Training loop structure (loss, backward, parameter update)
    - Softmax and cross-entropy for classification
    - Minibatching and basic learning-curve plotting
    - Interpreting learned weights on a toy credit-score dataset
    - Small-scale MNIST experiment flow
  tasks:
    - Run the fully-worked linear estimator and interpret its behavior.
    - Implement the Linear layer's forward and backward methods.
    - Build and train a two-layer linear network; verify loss decreases.
    - Implement ReLU (and optionally tanh) and their backward passes.
    - Construct a one-hidden-layer MLP using your modules; train and explain.
    - Perform gradient-sanity checks (e.g., tiny batch finite-difference check).
    - Interpret weights on the credit-score toy dataset (regularization, effects).
    - Train a tiny MNIST model with softmax and cross-entropy using minibatches.
    - Document design choices, checks, and results with brief plots/tables.    
  first_draft:
    description: "A short first draft, scored 1 to 3 in each category. Submit it by its due date and use the feedback in your final draft."
    rubric:
      - description: "Stage 2 linear layers"
        one: "The Linear layer does not run yet."
        two: "Forward runs, but backward is missing or wrong."
        three: "Forward and backward run and two layers train with a falling loss."
      - description: "Stage 3 activations or MLP started"
        one: "No activation or MLP code yet."
        two: "Activations are written, but the MLP does not run."
        three: "Activations and an MLP forward pass run, with backward started."
      - description: "Questions for feedback"
        one: "No questions or notes."
        two: "A question or blocker is described, but not what you tried."
        three: "Specific questions about what is hard, with what you already tried."
      - description: "Submitted on time"
        one: "Submitted two or more days late, or not at all."
        two: "Submitted up to one day late."
        three: "Submitted on or before the due date and time."
      - description: "Documentation"
        one: "No comments or notes on what runs."
        two: "Some comments or notes, but a reader cannot tell how to run the draft."
        three: "Comments on the main steps and a short note saying what works, what does not, and how to run it."
      - description: "Files and organization"
        one: "Draft files are missing, scattered, or mixed with junk (checkpoints, caches, old copies)."
        two: "The draft files are there but loose, out of order, or with a few stray files."
        three: "One tidy submission with only the draft files, in the same order as the assignment's stages."
      - description: "Naming"
        one: "Draft files have default names (Untitled.ipynb, IMG_0042.jpg), and the file or function names the assignment specifies are not used."
        two: "Draft names are mostly clear, but the names the assignment specifies are not followed everywhere, or the naming style changes from file to file."
        three: "The names the assignment specifies are followed (for example Linear, ReLU, Tanh, MLP, forward, backward, dW and db), and any other names are clear and use one convention throughout."
  rubric:
    - weight: 3
      description: "Stage 1: run the linear function estimator and answer the checkpoints"
      preemerging: "The checkpoint answers are missing, or they do not address the questions."
      beginning: "Each answer is a sentence with no reason."
      progressing: "Each answer is correct and gives a reason from the course material or your run."
      proficient: "Each answer is correct and gives a reason with an example or number from your own run of the estimator."
    - weight: 3
      description: "Stage 2.1: Linear layer forward"
      preemerging: "Linear.forward is incomplete or does not run."
      beginning: "It runs, but the output shape or a hand-computed value is wrong, or the answer is hardcoded."
      progressing: "It runs and passes a shape check and a hand-computed value, with one small defect or missing check."
      proficient: "It runs, passes a shape check and a hand-computed value, and your submission shows both checks."
    - weight: 6
      description: "Stage 2.1: Linear layer backward (gradients for W and b, and dx)"
      preemerging: "Linear.backward is incomplete or does not run."
      beginning: "It runs, but it fails a finite-difference gradient check, or the answer is hardcoded."
      progressing: "It runs and passes a finite-difference gradient check, with one small defect or missing check."
      proficient: "It runs, passes a finite-difference gradient check on a tiny batch, and your submission shows the check."
    - weight: 5
      description: "Stage 2.2: two linear layers composed with a training loop"
      preemerging: "The two-layer training loop or its checkpoint answers are incomplete or do not run."
      beginning: "The loop runs, but the training loss does not fall, or the answer is hardcoded."
      progressing: "The loop runs with a falling loss, and the checkpoints are answered, with one small gap."
      proficient: "The loop runs with a falling loss, and the checkpoints are answered correctly, including why stacked linear layers are still linear."
    - weight: 5
      description: "Stage 3.1: activation modules and gradients (ReLU and tanh)"
      preemerging: "The activation forward or backward functions are incomplete or do not run."
      beginning: "They run, but they fail a finite-difference or hand check, or the ReLU mask is not on the pre-activation, or the answer is hardcoded."
      progressing: "They run, pass a finite-difference or hand check, and the ReLU mask uses the pre-activation, with one small defect or missing check."
      proficient: "They run, pass a finite-difference or hand check, the ReLU mask uses the pre-activation, and your submission shows the check."
    - weight: 7
      description: "Stage 3.2: MLP forward and backward passes"
      preemerging: "MLP.forward or MLP.backward is incomplete or does not run."
      beginning: "They run, but they fail a finite-difference gradient check on a tiny network, or the answer is hardcoded."
      progressing: "They run and pass a finite-difference gradient check on a tiny network, with one small defect or missing check."
      proficient: "They run, pass a finite-difference gradient check on a tiny network, and your submission shows the check."
    - weight: 4
      description: "Stage 3.3: training on a nonlinear target with predictions versus ground truth"
      preemerging: "The predictions versus ground truth plot is missing, or has no axis labels or legend."
      beginning: "The plot is labeled, but the fit does not follow the nonlinear target."
      progressing: "The plot is labeled and the fit follows the nonlinear target, with one unclear part."
      proficient: "The plot is labeled, the fit follows the nonlinear target, and your discussion refers to it."
    - weight: 6
      description: "Stage 4: credit score estimator with L2-regularized loss and weight interpretation"
      preemerging: "The MSE plus L2 loss or the added regularization gradient is incomplete or does not run."
      beginning: "They run, but there is no loss curve, or the feature weights are not ranked or interpreted, or the answer is hardcoded."
      progressing: "They run with a loss curve, and the feature weights are ranked and interpreted, with one small defect or missing check."
      proficient: "They run with a loss curve, the L2 gradient matches the mini-check, and the feature weights are ranked and interpreted with their signs."
    - weight: 5
      description: "Stage 5.2: softmax and cross-entropy"
      preemerging: "The softmax or the mean negative log-likelihood (with the epsilon guard) is incomplete or does not run."
      beginning: "They run, but the mini-check values are wrong, or the answer is hardcoded."
      progressing: "They run and match the hand-computed values of the mini-check, with one small defect or missing check."
      proficient: "They run, match the hand-computed values of the mini-check (about 0 and 0.693), and your submission shows the check."
    - weight: 6
      description: "Stage 5.3: two-layer MNIST classifier with minibatch SGD, accuracy over epochs and H and learning-rate trials"
      preemerging: "The accuracy over epochs and training loss plots are missing, or have no axis labels or legend."
      beginning: "The plots are labeled, but they do not show the effect of different hidden sizes H and learning rates."
      progressing: "The plots are labeled and show the effect of different H and learning rates, with one unclear part."
      proficient: "The plots are labeled, show the effect of different H and learning rates, and your discussion refers to them."
    - weight: 3
      description: "Stage 6: TensorFlow version runs"
      preemerging: "The TensorFlow credit score model is incomplete or does not run."
      beginning: "It runs, but its training curve or printed weights are missing, or the answer is hardcoded."
      progressing: "It runs and shows its training curve and printed weights, with one small gap."
      proficient: "It runs, shows its training curve and printed weights, and you compare the weights with your Stage 4 results."
    - weight: 7
      description: "Stage 7: your own dataset and network, with a hyperparameter report"
      preemerging: "A sentence or two on your network, with no evidence from your results."
      beginning: "The report names your choices (hyperparameters, layers and neurons, data split, evaluation) but ties no plot, table or number to them."
      progressing: "The report covers every choice and gives training and testing results with numbers or plots, and explains the cause of what you see."
      proficient: "The report covers every choice with a reason, gives training and testing results with numbers or plots, explains the cause, and says what you would change or test next."
    - weight: 8
      description: "Short report: checkpoints and what each added component buys"
      preemerging: "A sentence or two on what depth, nonlinearity, regularization, minibatching and softmax with cross-entropy add, with no evidence from your results."
      beginning: "The report describes each component but ties no plot, table or number from your run to it."
      progressing: "The report cites numbers or plots from your run for the checkpoints and explains what most components add."
      proficient: "The report answers the checkpoints, cites numbers or plots for what each component adds (depth, nonlinearity, regularization, minibatching, softmax with cross-entropy), and explains the cause."
    - weight: 5
      description: "Submitted on time"
      preemerging: "Not submitted before it closes, 10 days after the due date."
      beginning: "Submitted two or more days late, before it closes. The 10% per day late penalty also applies."
      progressing: "Submitted up to one day late. The 10% late penalty also applies."
      proficient: "Submitted on or before the due date and time."
    - weight: 3
      description: "Submission logistics"
      preemerging: "Submitted in the wrong place or format, or split across several submissions, so the grader has to ask for it."
      beginning: "Submitted in the right place, but with the wrong file type, more than one submission, or links that do not open."
      progressing: "Submitted once in the right place with the right file types, with one broken link or stray file."
      proficient: "One ZIP on Canvas, correct file types, and every link opens."
    - weight: 4
      description: "Documented"
      preemerging: "Almost no comments or notes, and a reader cannot tell how to run your work."
      beginning: "Some comments or notes, but a reader cannot tell what each stage does or how to run it."
      progressing: "Each function has a docstring or comment, each stage has a markdown note, and seeds, hyperparameters and library versions are listed, with one gap."
      proficient: "Each function has a docstring or comment, each stage has a markdown note, seeds, hyperparameters and library versions are listed, and a reader can run it from your notes alone."
    - weight: 3
      description: "All required files included"
      preemerging: "More than half of the items in What to Turn In are missing."
      beginning: "One or two required items are missing, empty, or will not open."
      progressing: "Every required item is present and opens, but one is incomplete."
      proficient: "Every item in What to Turn In is present, opens, and is complete: the code for all stages, the short report (Markdown or PDF) that addresses the checkpoints, the training plots (loss per stage and MNIST accuracy over epochs), the Stage 6 output, and the Stage 7 report."
    - weight: 3
      description: "Nothing extraneous"
      preemerging: "The submission includes build output, a virtual environment, large data files, a secret, or several old copies."
      beginning: "The submission includes several stray items (.DS_Store, __pycache__, .ipynb_checkpoints, duplicate or old versions)."
      progressing: "One or two stray files that do not affect the work."
      proficient: "Only the required items: no checkpoints, caches, virtual environments, data dumps, old copies or secrets."
    - weight: 3
      description: "Well organized"
      preemerging: "The notebook or files are in no clear order, or cells fail when run top to bottom."
      beginning: "Some structure, but the order is hard to follow or the layout changes from section to section."
      progressing: "A clear structure with one inconsistency."
      proficient: "The notebook follows the stage order with a heading per stage, runs top to bottom without edits, and formatting is consistent."
    - weight: 3
      description: "Properly named"
      preemerging: "Files and code have default or unclear names (Untitled.ipynb, final2.py, x1), and the names the assignment gives are not used."
      beginning: "Some names are clear or follow the assignment, but others are generic, or the naming style is inconsistent."
      progressing: "The names the assignment gives are used (Linear, ReLU, Tanh, MLP, forward, backward, dW and db), and other names are clear and consistent, with one exception."
      proficient: "The names the assignment gives are used (Linear, ReLU, Tanh, MLP, forward, backward, dW and db), and other names are clear and use one convention throughout."
    - weight: 8
      description: "Use of first draft feedback"
      preemerging: "No sign that the first-draft feedback was read, and the revision does not mention it."
      beginning: "The feedback is mentioned, but the revision changes little."
      progressing: "The revision changes things in response to the feedback, and a short note says what changed and why."
      proficient: "The revision responds to the feedback throughout, and a short reflection says what changed, what did not, and why."
tags:
  - ai
---

## What to Do

**Workload:** about 14 to 16 hours (estimate; seven stages, two library installs, and a dataset of your own). Worked examples with real output are in [the neural networks tutorial](https://www.billmongan.com/Ursinus-CS477/Tutorials/NeuralNetworks).

You build a neural network from scratch, one piece at a time. The first stage is complete, so you only run it. Each later stage hands you less. Use any Python editor, or [Google Colab](https://colab.research.google.com/). Look for the **TODO** comments: they mark what you write.

| Stage | What you do |
|---|---|
| 1 | Run a complete linear estimator. |
| 2 | Fill in a `Linear` layer, and chain two of them. |
| 3 | Write ReLU and tanh and their gradients, then train an MLP on a nonlinear target. |
| 4 | Add L2 regularization, and interpret weights on a credit score dataset. |
| 5 | Write softmax and cross-entropy, and train a classifier on digits with minibatches. |
| 6 | Run the TensorFlow version. |
| 7 | Train a network on your own data. |

### Stage 0: Shared utilities

These helpers handle seeds, plotting and checking that two arrays match.

```python
import math, random
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
random.seed(42)

def plot_series(xs, ys, title=""):
    plt.figure()
    plt.plot(xs, ys)
    plt.xlabel("step/epoch")
    plt.ylabel("value")
    if title:
        plt.title(title)
    plt.show()
    
# Check that two matrices are approximately equal in value, with some tolerance for rounding error    
def assert_close(name, got, want, atol=1e-7, rtol=1e-5):
    ok = np.allclose(got, want, atol=atol, rtol=rtol)
    print(f"[{name}] match:", ok, f"(max abs err ~ {np.max(np.abs(got - want)) if got.shape == want.shape else 'shape mismatch'})")
    if not ok:
        print("   shapes:", got.shape, "vs", want.shape)
```

### Stage 1: A linear estimator (run it)

Fit a line $$\hat{y} = wx + b$$ to noisy data. You write nothing here. Run it, read each step (forward pass, MSE, gradients, update), and answer the checkpoints.

```python
# 1) Generate data from y = a*x + b + noise
n = 200
true_a, true_b = 2.5, -0.7
x = np.linspace(-2, 2, n)
noise = 0.25 * np.random.randn(n)
y = true_a * x + true_b + noise

# 2) Initialize parameters
w = np.random.randn()
b = np.random.randn()

# 3) Training loop (gradient descent)
lr = 0.05
losses = []
for step in range(800):
    yhat = w * x + b                    # forward
    err = yhat - y                      # residuals
    loss = np.mean(err**2)              # MSE
    # gradients dMSE/dw, dMSE/db
    dw = 2 * np.mean(err * x)
    db = 2 * np.mean(err)
    # update
    w -= lr * dw
    b -= lr * db
    losses.append(loss)

print({"w": w, "b": b, "true_a": true_a, "true_b": true_b})
plot_series(range(len(losses)), losses, title="MSE over steps")
```

**You should see:** `w` close to 2.5 and `b` close to -0.7, with the MSE falling steadily.

**Checkpoints (answer briefly in your report):**

1. Why does the MSE decrease? What would a much larger learning rate do?
2. If `x` were all near zero, which parameter (`w` or `b`) would be easier to learn? Why?

### Stage 2: Linear layers (fill in)

Stacked linear layers with no activation are still one linear function overall, but they are good practice for shapes and chaining.

**2.1 Write a `Linear` layer.** Fill in the two TODOs.

```python
class Linear:
    def __init__(self, in_dim, out_dim):
        # Xavier/Glorot for linear-only is fine
        limit = math.sqrt(6/(in_dim+out_dim))
        self.W = np.random.uniform(-limit, limit, size=(out_dim, in_dim))
        self.b = np.zeros((out_dim,))
        # grads
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        # cache
        self.x = None

    def forward(self, x):
        """x: (batch, in_dim) -> out: (batch, out_dim)"""
        self.x = x
        
        # TODO: return x @ self.W.T + self.b 
        out = None  # TODO
        
        return out

    def backward(self, dout):
        """dout: (batch, out_dim) -> returns dx: (batch, in_dim)
        Fills self.dW, self.db."""
        
        # In case a simple list [...] is passed here, make it a matrix [[...]], 
        # since in general it could be a matrix of arbitrary dimension
        dout = np.atleast_2d(np.asarray(dout))   # ensure the shape of dout is (B, out_dim)
        x = np.atleast_2d(np.asarray(self.x)) # ensure the shape of x is (B, in_dim)
        
        # TODO: compute grads wrt W, b, and return dx
        dx = None  # TODO
        
        return dx
```

- **Forward:** return `x @ self.W.T + self.b`. Each input row is multiplied by `W`, and `b` is added to every row. If `@` is not available, use `np.matmul(x, self.W.T)`.
- **Backward:** `dout` is how the loss changes with the layer's output. Compute `self.dW` as `dout.T @ x`, `self.db` as `dout.sum(axis=0)` (the bias is added to every row, so its gradient sums over the batch), and `dx` as `dout @ self.W`, which you return so the previous layer can use it.

**2.2 Compose two layers.** Run this. It chains `x -> lin1 -> lin2 -> yhat`, computes the MSE, sends the gradient back through `lin2` and then `lin1` (the chain rule in code), and updates each layer with SGD.

```python
lin1 = Linear(in_dim=1, out_dim=4)
lin2 = Linear(in_dim=4, out_dim=1)

lr = 0.05
losses = []

# Reuse data from Stage 1
# Generate data from y = a*x + b + noise
n = 200
true_a, true_b = 2.5, -0.7
x = np.linspace(-2, 2, n)
noise = 0.25 * np.random.randn(n)
y = true_a * x + true_b + noise

# Format x and y into matrices to be used by the layer objects
X = x.reshape(-1, 1)  # (n,1)
Y = y.reshape(-1, 1)  # (n,1)

for epoch in range(200):
    # forward
    h = lin1.forward(X)
    yhat = lin2.forward(h)
    # loss
    err = yhat - Y
    loss = np.mean(err**2)
    losses.append(loss)
    # backward (dMSE/dyhat = 2*err/bs)
    bs = X.shape[0]
    dyhat = (2.0/bs) * err
    dh = lin2.backward(dyhat)
    _ = lin1.backward(dh)
    # SGD update
    for layer in (lin1, lin2):
        layer.W -= lr * layer.dW
        layer.b -= lr * layer.db

plot_series(range(len(losses)), losses, title="Two-layer linear: MSE")
```

**You should see:** the loss falling over the 200 epochs, and the finite-difference checks agreeing with `lin1.backward` and `lin2.backward`.

**Checkpoints:**

1. Does the loss fall steadily? If so, your `Linear` layer works.
2. Check `lin1.backward` and `lin2.backward` by finite differences on a tiny batch (3 points). Describe the result.
3. Why does stacking linear layers still give a linear map?

### Stage 3: A nonlinear MLP (fill in the activations)

A nonlinearity $$\sigma$$ gives the network more power. You write ReLU, ReLU's gradient and tanh's gradient.

**3.1 Activations.**

```python
def relu(x):
    # TODO: return elementwise max(0, x) using np.maximum()
    return None

def relu_backward(x, dout):   
    dx = np.empty_like(x) # make dx an array shaped like the input x so we can loop over it
    
    # TODO: 
    # if an element of x (a 2D matrix) is > 0, set the corresponding element of dx to the corresponding element of dout
    # otherwise, set the corresponding element of dx to 0
    
    return dx

def tanh(x):
    return np.tanh(x)

def tanh_backward(x, dout):
    # TODO: compute dout * d/dx tanh = dout * (1 - tanh(x)^2)
    return None
```

1. `relu`: use `np.maximum(0, x)`.
2. `relu_backward`: pass `dout` through where `x > 0`, and give 0 elsewhere. That is the chain rule with a mask: the upstream gradient times $$\sigma'(z)$$. You can use a loop, or `(x > 0)` as a mask in one line.
3. `tanh_backward`: fill in the formula in the TODO.

Check yourself:

```python
z = np.array([-2., 0., 3.])
print("relu(z):", relu(z))              # expect [0., 0., 3.]
dout = np.array([10., 10., 10.])
print("relu_backward:", relu_backward(z, dout))  # expect [0., 0., 10.]
```

**3.2 The MLP.** This is complete, so run it. `forward` caches the pre-activation `h_pre`, because the activation's gradient depends on the input to the nonlinearity. `backward` goes through `l2`, then the activation, then `l1`.

```python
class MLP:
    def __init__(self, in_dim, hidden_dim, out_dim, nonlin="relu"):
        self.l1 = Linear(in_dim, hidden_dim)
        self.l2 = Linear(hidden_dim, out_dim)
        self.nonlin = nonlin
        self.h_pre = None  # pre-activation cache

    def forward(self, x):
        z1 = self.l1.forward(x)
        self.h_pre = z1
        if self.nonlin == "relu":
            h = relu(z1)            
        else:
            h = tanh(z1)           
        yhat = self.l2.forward(h)
        return yhat, h

    def backward(self, dyhat, h):
        dh = self.l2.backward(dyhat)
        if self.nonlin == "relu":
            dz1 = relu_backward(self.h_pre, dh) 
        else:
            dz1 = tanh_backward(self.h_pre, dh) 
        dx = self.l1.backward(dz1)
        return dx
```

**3.3 Train on a nonlinear target.** Run this too.

```python
# Nonlinear data: y = sin(2*pi*x) + noise
n = 400
x2 = np.linspace(-1, 1, n)
y2 = np.sin(2*math.pi*x2) + 0.1*np.random.randn(n)
X2 = x2.reshape(-1,1)
Y2 = y2.reshape(-1,1)

model = MLP(in_dim=1, hidden_dim=32, out_dim=1, nonlin="relu")
lr = 0.005 # a smaller learning rate here
losses = []

for epoch in range(1500):
    yhat, h = model.forward(X2)
    err = yhat - Y2
    loss = np.mean(err**2)
    losses.append(loss)
    # backward
    dyhat = (2.0/X2.shape[0]) * err
    _ = model.backward(dyhat, h)
    # update
    for layer in (model.l1, model.l2):
        layer.W -= lr * layer.dW
        layer.b -= lr * layer.db

plot_series(range(len(losses)), losses, title="Nonlinear MLP: MSE")
```

**You should see:** the ReLU MLP fitting the sine curve; `nonlin="tanh"` usually fits more smoothly on this target.

**Questions:**

1. Swap in `nonlin="tanh"`. Which fits better here, and why? Refer to bias and variance.
2. Raise the epochs from `1500` to `15000`. What happens, and why?
3. Plot the predictions against the ground truth to see the fit.

### Stage 4: Credit scores and L2 regularization (fill in)

Fit a linear model to estimate credit scores from three features (utilization, age, late payments), then read the weights. The features are normalized so they share a scale: subtract each feature's mean and divide by its standard deviation.

```python
# Example synthetic credit-like features 
# Features: [utilization, age, late_payments]
Xc = np.array([
    [0.10, 45, 0],
    [0.90, 22, 3],
    [0.40, 31, 1],
    [0.20, 52, 0],
    [0.70, 28, 2],
], dtype=float)

# Target score (higher is better)
yc = np.array([720, 580, 660, 740, 610], dtype=float).reshape(-1,1)

# Normalize features for stability
mu, sigma = Xc.mean(axis=0, keepdims=True), Xc.std(axis=0, keepdims=True) + 1e-8
Xn = (Xc - mu)/sigma

lin = Linear(in_dim=Xn.shape[1], out_dim=1)
```

Fill in the two TODOs in the training loop:

```python
lam = 1e-2  # try 0, 1e-2, 1e-1
lr = 0.01
losses = []
for epoch in range(1000):
    yhat = lin.forward(Xn)
    err = yhat - yc

    # TODO: Compute the total loss, and append to the losses array
    losses.append(loss)

    # backward
    bs = Xn.shape[0]
    dy = (2.0/bs) * err
    _ = lin.backward(dy)
    
    # TODO: Keep a running total of lin.dW (add to it) with the gradient from L2: d/dW lam||W||^2 = 2*lam*W
    
    # update
    lin.W -= lr * lin.dW
    lin.b -= lr * lin.db

plot_series(range(len(losses)), losses, title="Credit score with L2")

print("weights (on normalized features):\n", lin.W)
print("bias:", lin.b)
```

**You should see:** printed standardized weights, and the `assert_close` L2 gradient check reporting `True`.

1. Compute the MSE: square `yhat - yc`, and take `np.mean`.
2. Compute the L2 penalty: `lam` times the sum of squares of `lin.W` (use `np.sum`). With `lam = 0` you get plain MSE. A larger `lam` punishes large weights.
3. Add the two terms and call the total `loss`, so it is appended to `losses`.
4. Add the gradient of the penalty to `lin.dW` before the update: $$\partial/\partial W \, \lambda\|W\|^2 = 2\lambda W$$. Regularize the weights only, not the bias.

Smaller weights lower variance and help generalization. A larger `lam` adds bias and cuts variance.

Check your gradient:

```python
np.random.seed(3)
lin = Linear(in_dim=3, out_dim=1)
Xn = np.random.randn(5,3)
yc = np.random.randn(5,1)

# forward
yhat = lin.forward(Xn)
err = yhat - yc
bs = Xn.shape[0]
dy = (2.0/bs) * err

# grads without reg
_ = lin.backward(dy)
dW_no_reg = lin.dW.copy()

# grads with reg
lam = 0.01
_ = lin.backward(dy)            # recompute base grads
lin.dW += 2*lam*lin.W
dW_with_reg = lin.dW

assert_close("L2 grad delta", dW_with_reg - dW_no_reg, 2*lam*lin.W)
```

**Questions:**

1. Which features have the largest weights? What does each sign mean?
2. How does a larger `lam` change the weights and the fit? Connect it to bias, variance and overfitting.
3. By hand, use the weights and bias to score someone with `[0.30, 21, 0]`. Compare them with `[0.30, 65, 0]`. What does the difference mean?

### Stage 5: Digits with softmax and cross-entropy (fill in)

You build a two-layer classifier with minibatch SGD. First load the data. This code is complete, and `one_hot` makes an array of 0s with a 1 at the true class. (The notebook uses scikit-learn's digits, a small MNIST-style set.)

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
X, y = digits.data, digits.target
num_classes = 10

# Hold out 20 percent so the reported accuracy is not a training score.
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# one-hot helper
def one_hot(y, C):
    oh = np.zeros((y.shape[0], C), dtype=np.float32)
    oh[np.arange(y.shape[0]), y] = 1.0
    return oh

Y_train = one_hot(y_train, num_classes)
Y_val = one_hot(y_val, num_classes)
```

**5.2 Softmax and cross-entropy.** The network outputs raw scores (logits) $$z$$. Softmax turns them into probabilities that sum to 1:

$$
\hat{y}_i = \frac{e^{z_i}}{\sum_{j=1}^C e^{z_j}}
$$

For a one-hot label $$y$$, the cross-entropy loss is $$L = -\sum_{i=1}^C y_i \log(\hat{y}_i)$$. If the correct class is $$k$$, this is $$-\log(\hat{y}_k)$$: a heavy penalty when the model gives the right class a low probability. The gradient with respect to the logits is $$\nabla_z L = \hat{y} - y$$, so you never differentiate softmax directly.

```python
def softmax(logits):
    # logits: (batch, C)
    z = logits - logits.max(axis=1, keepdims=True)
    expz = np.exp(z)
    return expz / expz.sum(axis=1, keepdims=True)

def cross_entropy(probs, Y_true):
    # TODO: mean negative log-likelihood; use eps for stability
    eps = 1e-9
    return None

def softmax_cross_entropy_backward(probs, Y_true):
    # d/dlogits of CE with softmax fusion: (probs - Y)/batch
    bs = probs.shape[0]
    return (probs - Y_true) / bs
```

Fill in `cross_entropy`, the mean negative log-likelihood:

1. Take `np.log(probs + eps)`. The `eps` keeps you from computing `log(0)`.
2. Multiply by `Y_true` so only the true class remains, sum across classes with `.sum(axis=1)`, and negate.
3. Return the mean over the batch.

For example, with `Y_true[i] = [0, 1, 0]` and `logp[i] = [-2.0, -0.1, -3.0]`, only the middle term, $$-0.1$$, survives. A model that gives the right class probability 0.99 loses about 0.01. At probability 0.01, it loses about 4.6.

Check yourself:

```python
probs = np.array([[0.0, 1.0, 0.0]], dtype=np.float32)  # 100% on class 1
Yt = np.array([[0,1,0]], dtype=np.float32)             # true class is 1
print("CE perfect:", cross_entropy(probs, Yt))         # ~ 0.0

probs = np.array([[0.5, 0.5, 0.0]], dtype=np.float32)  # 50/50 split between 0 & 1
Y0 = np.array([[1,0,0]], dtype=np.float32)             # true class is 0
print("CE 50/50:", cross_entropy(probs, Y0))           # ~ 0.693 (ln 2)
```

`softmax_cross_entropy_backward` is given.

**5.3 Train the classifier.** This is complete. It builds `X -> fc1 -> ReLU -> fc2 -> softmax`, trains with minibatch SGD (each batch is a noisy gradient estimate), and plots the loss and accuracy. It reuses your earlier pieces, which is how libraries like PyTorch and TensorFlow are built.

```python
D = X_train.shape[1]     # 64 for the scikit-learn digits (8x8 images)
H = 64             # you can try other sizes: 32,128 etc.
C = num_classes    # 10 digits
EPOCHS = 500

model = MLP(in_dim=D, hidden_dim=H, out_dim=C, nonlin="relu")

lr = 0.01
batch = 128
losses_mlp = []
accs_mlp = []

for epoch in range(EPOCHS):
    perm = np.random.permutation(X_train.shape[0]) # shuffle the training data
    X_shuf, Y_shuf = X_train[perm], Y_train[perm]
    for i in range(0, X_train.shape[0], batch):
        Xb = X_shuf[i:i+batch]
        Yb = Y_shuf[i:i+batch]

        # Forward through model
        logits, h = model.forward(Xb)   # logits shape: (batch, C)
        probs = softmax(logits)

        # Loss
        loss = cross_entropy(probs, Yb)
        losses_mlp.append(loss)

        # Backward
        dyhat = softmax_cross_entropy_backward(probs, Yb)
        _ = model.backward(dyhat, h)

        # Update parameters
        for layer in (model.l1, model.l2):
            layer.W -= lr * layer.dW
            layer.b -= lr * layer.db

    # Held-out accuracy on the 20 percent split
    probs_all, _ = model.forward(X_val)
    pred = probs_all.argmax(axis=1)
    acc = (pred == y_val).mean()
    accs_mlp.append(acc)
    print(f"(MLP) epoch {epoch} val acc ~ {acc:.3f}")

# Plotting
plot_series(range(len(losses_mlp)), losses_mlp, title="Digits MLP: loss over steps")
plot_series(range(len(accs_mlp)), accs_mlp, title="Digits MLP: held-out accuracy")
```

**You should see:** the loss falling and the held-out accuracy reaching about 0.95 or higher within a few hundred epochs.

**Checkpoints:**

1. Derive the fused softmax and cross-entropy gradient to justify `softmax_cross_entropy_backward`.
2. Try different `H` and learning rates. How do the training curves change?

### Stage 6: The same idea in TensorFlow

Run this version of the credit score model. It uses `Dense` with an L2 regularizer, and prints the weights in standardized and original units. Compare them with your Stage 4 weights.

```python
import math
import random
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# Reproducibility
np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)

def plot_series(xs, ys, title=""):
    plt.figure()
    plt.plot(xs, ys)
    plt.xlabel("epoch")
    plt.ylabel("loss")
    if title:
        plt.title(title)
    plt.show()

def standardize_features(X):
    """
    Standardize columns to zero mean / unit variance.
    Returns X_std, mu, sigma
    """
    mu = X.mean(axis=0, keepdims=True)
    sigma = X.std(axis=0, keepdims=True) + 1e-8
    Xn = (X - mu) / sigma
    return Xn, mu, sigma

def unstandardize_linear_weights(W_std, b_std, mu, sigma):
    """
    Convert weights learned on standardized features back to original feature units.

    Model on standardized inputs:
        y = b_std + sum_j W_std[j] * (x_j - mu_j) / sigma_j

    Rearranged into original feature units:
        y = b_orig + sum_j W_orig[j] * x_j
    where:
        W_orig[j] = W_std[j] / sigma_j
        b_orig    = b_std - sum_j W_std[j] * mu_j / sigma_j
    """
    W_orig = W_std / sigma.ravel()
    b_orig = b_std - np.sum(W_std * (mu.ravel() / sigma.ravel()))
    return W_orig, b_orig

def main():
    # -----------------------------
    # 1) Toy "credit-like" dataset
    # Features: [utilization (0-1), age (years), late_payments (count)]
    # Target: FICO-like credit score (higher is better)
    # -----------------------------
    feature_names = ["utilization", "age", "late_payments"]
    X = np.array([
        [0.10, 45, 0],
        [0.90, 22, 3],
        [0.40, 31, 1],
        [0.20, 52, 0],
        [0.70, 28, 2],
    ], dtype=float)

    y = np.array([720, 580, 660, 740, 610], dtype=float).reshape(-1, 1)

    # Standardize inputs (the lab does this before linear regression)
    Xn, mu, sigma = standardize_features(X)

    # -----------------------------
    # 2) TensorFlow/Keras linear model with L2 regularization
    # -----------------------------
    lam = 1e-2  # try 0, 1e-2, 1e-1 to see the effect of regularization strength
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(Xn.shape[1],)),
        tf.keras.layers.Dense(
            units=1,
            activation=None,               # linear regression
            use_bias=True,
            kernel_regularizer=tf.keras.regularizers.L2(lam)  # adds λ * sum(W^2) to the loss
        )
    ])

    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=0.1),
        loss="mse"  # base data loss; regularization term is added automatically to total loss
    )

    # Custom callback to capture total loss each epoch
    class LossHistory(tf.keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.losses = []
        def on_epoch_end(self, epoch, logs=None):
            # logs["loss"] includes data loss + regularization penalties
            self.losses.append(float(logs["loss"]))

    history_cb = LossHistory()

    # Train
    EPOCHS = 1000
    model.fit(Xn, y, epochs=EPOCHS, verbose=0, callbacks=[history_cb])

    # Plot training curve (total loss: data + L2)
    plot_series(range(1, EPOCHS + 1), history_cb.losses, title=f"Credit score with L2 (λ={lam})")

    # -----------------------------
    # 3) Inspect learned parameters
    # -----------------------------
    W_std_tf, b_std_tf = model.layers[0].get_weights()  # W shape (in_dim, 1), b shape (1,)
    W_std = W_std_tf[:, 0].copy()           # (3,)
    b_std = float(b_std_tf[0])

    print("\n=== Weights on STANDARDIZED features (interpret magnitudes; sign shows direction) ===")
    for name, w in zip(feature_names, W_std):
        print(f"  {name:>14s}: {w:+.6f}")
    print(f"  {'bias':>14s}: {b_std:+.6f}")

    # Convert to original units for practitioner-friendly interpretation
    W_orig, b_orig = unstandardize_linear_weights(W_std, b_std, mu, sigma)

    print("\n=== Weights in ORIGINAL feature units (per unit change in raw feature) ===")
    for name, w in zip(feature_names, W_orig):
        print(f"  {name:>14s}: {w:+.6f} points per unit of {name}")
    print(f"  {'bias':>14s}: {b_orig:+.6f} (score when all features are zero)")

    # Rank features by absolute weight on standardized scale (safest for comparison)
    order = np.argsort(-np.abs(W_std))
    print("\nFeature influence ranking (by |weight| on standardized features):")
    for k in order:
        direction = "↑ (positive)" if W_std[k] >= 0 else "↓ (negative)"
        print(f"  {feature_names[k]:>14s}: |w|={abs(W_std[k]):.6f}  direction={direction}")

    # -----------------------------
    # 4) Example predictions
    # -----------------------------
    def predict_raw(features_row):
        x_row = np.array(features_row, dtype=float).reshape(1, -1)
        x_row_std = (x_row - mu) / sigma
        y_hat = model.predict(x_row_std, verbose=0)[0, 0]
        return y_hat

    p1 = [0.30, 21, 0]  # utilization 30%, age 21, no late payments
    p2 = [0.30, 65, 0]  # same utilization, older age, no late payments

    y1 = predict_raw(p1)
    y2 = predict_raw(p2)

    print("\n=== Example predictions (higher ≈ better) ===")
    print(f"  Person A {p1}: predicted score ≈ {y1:.2f}")
    print(f"  Person B {p2}: predicted score ≈ {y2:.2f}")

    # If desired, also compute using original-unit weights analytically:
    def predict_with_unstandardized(W_orig, b_orig, x_row):
        return float(np.dot(W_orig, np.array(x_row)) + b_orig)

    y1_alt = predict_with_unstandardized(W_orig, b_orig, p1)
    y2_alt = predict_with_unstandardized(W_orig, b_orig, p2)
    print("\nCheck (closed-form using original-unit weights):")
    print(f"  Person A: {y1_alt:.2f} | Person B: {y2_alt:.2f}")

if __name__ == "__main__":
    main()
```

**You should see:** the closed-form predictions matching `model.predict` to a few decimal places, and the age feature pulling the score in the direction your standardized weights imply.

### Stage 7: Your own network

Pick or make a dataset, and train a neural network from scratch, with scikit-learn, or with TensorFlow. Write a report that says how you chose hyperparameters, how many layers and neurons you used, how you split the data, how you evaluated the model, and your training and testing results.

**You should see:** a training and a testing metric on data the model never trained on, and a comparison with at least one baseline.

### Hints

- Start small: run tiny slices, and print shapes before a failing line. A matrix multiply `A @ B` needs matching inner dimensions.
- If the loss is `nan` or diverges, lower the learning rate and check your gradients with finite differences.
- If the loss does not fall, check that the ReLU mask uses the pre-activation `z1`, not the output `h`.
- For cross-entropy, use `np.log(probs + 1e-9)`, never `log(0)`.
- Normalize inputs, and set `np.random.seed(42)` so runs repeat.

### First draft

Submit a first draft by its due date, and use the feedback in your final draft. The draft needs the Stage 2 `Linear` layer training two layers, activations or the MLP started, and your questions.

## What to Turn In

Submit one ZIP per student on Canvas with:

1. Code for all stages (you may extend the provided notebooks).
2. A short report (Markdown or PDF) that answers the checkpoints and says what each added component buys you: depth, nonlinearity, regularization, minibatching, and softmax with cross-entropy.
3. Plots: training loss for each stage, and accuracy over epochs for the digits classifier.
4. The Stage 6 TensorFlow output (training curve and printed weights).
5. The Stage 7 report on your own network: dataset, hyperparameters, layers and neurons, data split, evaluation, and training and test results.

Name files so they say whose work they are and which assignment, using the same convention as your other course files. Keep the names `Linear`, `ReLU`, `Tanh`, `MLP`, `forward`, `backward`, `dW` and `db` where the code uses them. Leave out downloaded datasets, model checkpoints, virtual environments, `__pycache__`, `.ipynb_checkpoints`, and OS and IDE files (`.DS_Store`, `.idea`, `.vscode`). If you submit a Git repository, add a `.gitignore` for them.

## How It Is Graded

The rubric has a row for each stage, one for the short report, then rows for on time, logistics, documentation, files, organization, naming and use of first-draft feedback. Code rows are checked by the tests the stage gives you (shape checks, finite differences, the mini-checks). Report rows ask you to cite a plot or number from your own run.

## Self-Check

- [ ] Stage 1 is run, and its checkpoints are answered.
- [ ] `Linear.backward` and `MLP.backward` pass a finite-difference check on a tiny case.
- [ ] Every mini-check (ReLU, L2 gradient, cross-entropy) prints what the comment expects.
- [ ] You tried more than one `H` and learning rate in Stage 5.3.
- [ ] The notebook runs top to bottom, and the ZIP holds only the required items.
