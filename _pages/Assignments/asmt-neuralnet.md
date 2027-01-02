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
    - Implement ReLU and tanh and their backward passes.
    - Construct a one-hidden-layer MLP using your modules; train and explain.
    - Perform gradient-sanity checks with finite differences on tiny cases.
    - Interpret weights on the credit-score toy dataset (regularization, effects).
    - Train a tiny digits classifier with softmax and cross-entropy using minibatches.
    - Optional: design, train and evaluate a network on a dataset of your own.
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
    - weight: 6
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
    - weight: 5
      description: "Stage 3.3: training on a nonlinear target with predictions versus ground truth"
      preemerging: "The predictions versus ground truth plot is missing, or has no axis labels or legend."
      beginning: "The plot is labeled, but the fit does not follow the nonlinear target."
      progressing: "The plot is labeled and the fit follows the nonlinear target, with one unclear part."
      proficient: "The plot is labeled, the fit follows the nonlinear target, and your discussion refers to it."
    - weight: 7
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
    - weight: 8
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
    - weight: 10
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
      proficient: "Every item in What to Turn In is present, opens, and is complete: the filled-in starter notebook, the short report (Markdown or PDF) that addresses the checkpoints, and the training plots (loss per stage and digits accuracy over epochs)."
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

**Workload:** about 9 hours (estimate; six graded stages, one starter notebook, and an optional practice page). Worked examples with real output are in [the neural networks tutorial]({{ site.baseurl }}/Tutorials/NeuralNetworks).

Start from the complete starter notebook: [NeuralNet_Starter.ipynb]({{ site.baseurl }}/files/notebooks/NeuralNet_Starter.ipynb) ([open in Colab](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/NeuralNet_Starter.ipynb)). Every non-graded cell is written for you. The graded parts are **TODO** cells that raise `NotImplementedError`; fill those, run the notebook from top to bottom, and submit the filled notebook.

| Stage | What you do |
|---|---|
| 0 | Run the shared utilities. |
| 1 | Run a complete linear estimator. |
| 2 | Fill in a `Linear` layer, and chain two of them. |
| 3 | Write ReLU and tanh and their gradients, then train an MLP on a nonlinear target. |
| 4 | Add L2 regularization, and interpret weights on a credit score dataset. |
| 5 | Write softmax and cross-entropy, and train a classifier on digits with minibatches. |
| 6 | Run the TensorFlow version. |
| 7 | Optional practice: train a network on a dataset of your own. |

### Stage 0: Shared utilities

These helpers handle seeds, plotting and checking that two arrays match. They are complete. Run this cell once at the start.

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


def assert_close(name, got, want, atol=1e-7, rtol=1e-5):
    ok = np.allclose(got, want, atol=atol, rtol=rtol)
    print(f"[{name}] match:", ok, "(max abs err ~ " +
          (f"{np.max(np.abs(got - want)):.3e}" if getattr(got, 'shape', None) == getattr(want, 'shape', None) else 'shape mismatch') + ")")
    if not ok:
        print("   shapes:", getattr(got, 'shape', None), "vs", getattr(want, 'shape', None))


def check_gradients(loss_fn, x, analytic_grad, eps=1e-6):
    """Central finite-difference gradient of loss_fn around x, compared with analytic_grad."""
    num = np.zeros_like(x)
    it = np.nditer(x, flags=['multi_index'])
    while not it.finished:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        hi = loss_fn()
        x[i] = old - eps
        lo = loss_fn()
        x[i] = old
        num[i] = (hi - lo) / (2 * eps)
        it.iternext()
    assert_close("numeric vs analytic", num, analytic_grad)
```

**You should see:** the cell runs without output or errors, and the helpers are ready for the stages below.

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
    dw = 2 * np.mean(err * x)           # dMSE/dw
    db = 2 * np.mean(err)               # dMSE/db
    w -= lr * dw
    b -= lr * db
    losses.append(loss)

print({"w": w, "b": b, "true_a": true_a, "true_b": true_b})
plot_series(range(len(losses)), losses, title="MSE over steps")
```

**You should see:** `w` about `2.51`, `b` about `-0.71`, and the MSE falling steadily.

**Checkpoints (answer briefly in your report):**

1. Why does the MSE decrease? What would a much larger learning rate do?
2. If `x` were all near zero, which parameter (`w` or `b`) would be easier to learn? Why?

### Stage 2: Linear layers (fill in)

Stacked linear layers with no activation are still one linear function overall, but they are good practice for shapes and chaining.

**2.1 Write a `Linear` layer.** Fill in the two TODOs. `forward` turns a batch of inputs into a batch of outputs. `backward` receives how the loss changes with the layer's output, fills `dW` and `db`, and returns the gradient with respect to the input so the previous layer can use it.

```python
class Linear:
    def __init__(self, in_dim, out_dim):
        # Xavier/Glorot for linear-only is fine
        limit = math.sqrt(6/(in_dim+out_dim))
        self.W = np.random.uniform(-limit, limit, size=(out_dim, in_dim))
        self.b = np.zeros((out_dim,))
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.x = None

    def forward(self, x):
        """x: (batch, in_dim) -> out: (batch, out_dim)"""
        self.x = x
        raise NotImplementedError("TODO: Linear.forward")

    def backward(self, dout):
        """dout: (batch, out_dim) -> returns dx: (batch, in_dim)
        Fills self.dW, self.db."""
        dout = np.atleast_2d(np.asarray(dout))   # ensure the shape of dout is (B, out_dim)
        x = np.atleast_2d(np.asarray(self.x))   # ensure the shape of x is (B, in_dim)
        raise NotImplementedError("TODO: Linear.backward")
```

- **Forward:** return `x @ self.W.T + self.b`. Each input row is multiplied by `W`, and `b` is added to every row. If `@` is not available, use `np.matmul(x, self.W.T)`.
- **Backward:** `dout` is how the loss changes with the layer's output. Compute `self.dW` as `dout.T @ x`, `self.db` as `dout.sum(axis=0)` (the bias is added to every row, so its gradient sums over the batch), and `dx` as `dout @ self.W`, which you return so the previous layer can use it.

Check `Linear.backward` by finite differences on a tiny case:

```python
np.random.seed(0)
lin_check = Linear(in_dim=2, out_dim=3)
xt = np.random.randn(4, 2)
dout_t = np.random.randn(4, 3)

def loss_fn():
    return float(np.sum(lin_check.forward(xt) * dout_t))

lin_check.forward(xt)
_ = lin_check.backward(dout_t)
check_gradients(loss_fn, lin_check.W, lin_check.dW)
check_gradients(loss_fn, lin_check.b, lin_check.db)
```

**You should see:** both `check_gradients` calls print `match: True`.

**2.2 Compose two layers.** Run this. It chains `x -> lin1 -> lin2 -> yhat`, computes the MSE, sends the gradient back through `lin2` and then `lin1` (the chain rule in code), and updates each layer with SGD.

```python
lin1 = Linear(in_dim=1, out_dim=4)
lin2 = Linear(in_dim=4, out_dim=1)

lr = 0.05
losses = []

# Reuse data from Stage 1
n = 200
true_a, true_b = 2.5, -0.7
x = np.linspace(-2, 2, n)
noise = 0.25 * np.random.randn(n)
y = true_a * x + true_b + noise

# Format x and y into matrices to be used by the layer objects
X = x.reshape(-1, 1)  # (n,1)
Y = y.reshape(-1, 1)  # (n,1)

for epoch in range(200):
    h = lin1.forward(X)
    yhat = lin2.forward(h)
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

print(f"two-layer linear MSE: first epoch {losses[0]:.4f}, final epoch {losses[-1]:.4f}")
plot_series(range(len(losses)), losses, title="Two-layer linear: MSE")
```

**You should see:** the loss falling from about `17` to about `0.06`, and the finite-difference checks agreeing with `lin1.backward` and `lin2.backward`.

**Checkpoints:**

1. Does the loss fall steadily? If so, your `Linear` layer works.
2. Check `lin1.backward` and `lin2.backward` by finite differences on a tiny batch (3 points). Describe the result.
3. Why does stacking linear layers still give a linear map?

### Stage 3: A nonlinear MLP (fill in the activations)

A nonlinearity $$\sigma$$ gives the network more power. You write ReLU, ReLU's gradient and tanh's gradient. `tanh` itself is given.

**3.1 Activations.**

```python
def relu(x):
    raise NotImplementedError("TODO: relu")


def relu_backward(x, dout):
    dx = np.empty_like(x)  # make dx an array shaped like the input x
    raise NotImplementedError("TODO: relu_backward")


def tanh(x):
    return np.tanh(x)


def tanh_backward(x, dout):
    raise NotImplementedError("TODO: tanh_backward")
```

1. `relu`: use `np.maximum(0, x)`.
2. `relu_backward`: pass `dout` through where `x > 0`, and give 0 elsewhere. That is the chain rule with a mask: the upstream gradient times $$\sigma'(z)$$. You can use a loop, or `(x > 0)` as a mask in one line.
3. `tanh_backward`: fill in the formula in the TODO.

Check yourself:

```python
z = np.array([-2., 0., 3.])
print("relu(z):", relu(z))                        # expect [0., 0., 3.]
dout = np.array([10., 10., 10.])
print("relu_backward:", relu_backward(z, dout))  # expect [0., 0., 10.]
print("tanh_backward:", tanh_backward(z, dout))
```

**You should see:** `[0. 0. 3.]`, `[ 0.  0. 10.]`, and a tanh gradient smaller than `dout` wherever `tanh(z)` is not zero.

**3.2 The MLP.** This is complete, so run it. `forward` caches the pre-activation `h_pre`, because the activation's gradient depends on the input to the nonlinearity. `backward` goes through `l2`, then the activation, then `l1`.

```python
class MLP:
    def __init__(self, in_dim, hidden_dim, out_dim, nonlin="relu"):
        self.l1 = Linear(in_dim, hidden_dim)
        self.l2 = Linear(hidden_dim, out_dim)
        # Start the hidden units slightly active so gradients flow at step 0.
        self.l1.b = np.full(hidden_dim, 0.1)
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

Check the whole `MLP.backward` by finite differences on a tiny network:

```python
np.random.seed(0)
mlp_check = MLP(in_dim=2, hidden_dim=3, out_dim=2)
xt = np.random.randn(4, 2)
dout_t = np.random.randn(4, 2)

def loss_fn():
    yhat, _ = mlp_check.forward(xt)
    return float(np.sum(yhat * dout_t))

yhat, h = mlp_check.forward(xt)
_ = mlp_check.backward(dout_t, h)
for name, param, grad in (("l1.W", mlp_check.l1.W, mlp_check.l1.dW),
                          ("l1.b", mlp_check.l1.b, mlp_check.l1.db),
                          ("l2.W", mlp_check.l2.W, mlp_check.l2.dW),
                          ("l2.b", mlp_check.l2.b, mlp_check.l2.db)):
    check_gradients(loss_fn, param, grad)
```

**You should see:** four `match: True` lines.

**3.3 Train on a nonlinear target.** Run this too. The input is scaled to unit spread, and training uses minibatches.

```python
# Nonlinear data: y = sin(2*pi*x) + noise
n = 400
x2 = np.linspace(-1, 1, n)
y2 = np.sin(2*math.pi*x2) + 0.1*np.random.randn(n)
X2 = x2.reshape(-1, 1)
Y2 = y2.reshape(-1, 1)

# Scale the input so its spread is about one; gradients then step evenly.
mu_x, sigma_x = X2.mean(), X2.std()
X2s = (X2 - mu_x) / sigma_x

model = MLP(in_dim=1, hidden_dim=64, out_dim=1, nonlin="relu")
lr = 0.01
batch = 64
epochs = 20000
epoch_losses = []

for epoch in range(epochs):
    perm = np.random.permutation(X2s.shape[0])
    X_shuf, Y_shuf = X2s[perm], Y2[perm]
    total = 0.0
    for i in range(0, X2s.shape[0], batch):
        Xb = X_shuf[i:i+batch]
        Yb = Y_shuf[i:i+batch]
        yhat, h = model.forward(Xb)
        err = yhat - Yb
        total += np.mean(err**2) * Xb.shape[0]
        dyhat = (2.0/Xb.shape[0]) * err
        _ = model.backward(dyhat, h)
        for layer in (model.l1, model.l2):
            layer.W -= lr * layer.dW
            layer.b -= lr * layer.db
    epoch_losses.append(total / X2s.shape[0])

print(f"MSE before training: {epoch_losses[0]:.4f}")
print(f"MSE after {epochs} epochs: {epoch_losses[-1]:.4f}")
plot_series(range(epochs), epoch_losses, title="Nonlinear MLP: MSE over epochs")

# Predictions against ground truth
plt.figure()
plt.scatter(x2, y2, s=6, label="data")
plt.plot(x2, model.forward(X2s)[0], color="red", label="fit")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.show()
```

**You should see:** the MSE falling from about `0.57` to about `0.009`, with the fit tracking both sine periods. With `nonlin="tanh"` it reaches about `0.009`.

**Questions:**

1. Swap in `nonlin="tanh"`. Which fits better here, and why? Refer to bias and variance.
2. Raise the epochs from `20000` to `40000`. What happens, and why?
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

Write `total_loss(yhat, y, W, lam)` once: the training loop and the finite-difference check both call it. Fill in its TODO (the total loss) and the TODO in the loop that adds the gradient of the L2 penalty to `lin.dW` before the update.

```python
def total_loss(yhat, y, W, lam):
    raise NotImplementedError("TODO: total loss")


lam = 1e-2  # try 0, 1e-2, 1e-1
lr = 0.01
losses = []
for epoch in range(1000):
    yhat = lin.forward(Xn)
    err = yhat - yc

    losses.append(total_loss(yhat, yc, lin.W, lam))

    bs = Xn.shape[0]
    dy = (2.0/bs) * err
    _ = lin.backward(dy)

    # TODO: add the gradient of the L2 penalty to lin.dW before the update
    raise NotImplementedError("TODO: L2 gradient")

    lin.W -= lr * lin.dW
    lin.b -= lr * lin.db

plot_series(range(len(losses)), losses, title="Credit score with L2")

print("weights (on normalized features):", lin.W)
print("bias:", lin.b)
```

**You should see:** standardized weights near `[-16.2, 28.7, -17.4]` with bias near `662`, and the finite-difference L2 gradient check reporting `match: True`.

1. Compute the MSE: square `yhat - yc`, and take `np.mean`.
2. Compute the L2 penalty: `lam` times the sum of squares of `lin.W` (use `np.sum`). With `lam = 0` you get plain MSE. A larger `lam` punishes large weights.
3. Add the two terms and return the total from `total_loss`; the training loop appends it to `losses`.
4. Add the gradient of the penalty to `lin.dW` before the update: $$\partial/\partial W \, \lambda\|W\|^2 = 2\lambda W$$. Regularize the weights only, not the bias.

Smaller weights lower variance and help generalization. A larger `lam` adds bias and cuts variance.

Check your L2 gradient by finite differences. The check calls the same `total_loss` you wrote; it compares your regularized `lin.dW` with a central difference.

```python
np.random.seed(3)
lin = Linear(in_dim=3, out_dim=1)
Xn = np.random.randn(5,3)
yc = np.random.randn(5,1)
lam = 0.01

def numeric_loss():
    yhat = lin.forward(Xn)
    return total_loss(yhat, yc, lin.W, lam)

lin.forward(Xn)
err = lin.forward(Xn) - yc
_ = lin.backward((2.0/Xn.shape[0]) * err)
raise NotImplementedError("TODO: L2 gradient")
check_gradients(numeric_loss, lin.W, lin.dW)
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

For a one-hot label $$y$$, the cross-entropy loss is $$L = -\sum_{i=1}^C y_i \log(\hat{y}_i)$$. If the correct class is $$k$$, this is $$-\log(\hat{y}_k)$$: a heavy penalty when the model gives the right class a low probability. The gradient with respect to the logits is $$\nabla_z L = \hat{y} - y$$, so you never differentiate softmax directly. Fill in `cross_entropy`, the mean negative log-likelihood, with an epsilon guard so you never take `log(0)`. `softmax_cross_entropy_backward` is given.

```python
def softmax(logits):
    # logits: (batch, C)
    z = logits - logits.max(axis=1, keepdims=True)
    expz = np.exp(z)
    return expz / expz.sum(axis=1, keepdims=True)

def cross_entropy(probs, Y_true):
    eps = 1e-9
    raise NotImplementedError("TODO: cross_entropy")

def softmax_cross_entropy_backward(probs, Y_true):
    # d/dlogits of CE with softmax fusion: (probs - Y)/batch
    bs = probs.shape[0]
    return (probs - Y_true) / bs
```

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

**You should see:** about `0.0` and about `0.69`.

**5.3 Train the classifier.** This is complete. It builds `X -> fc1 -> ReLU -> fc2 -> softmax`, trains with minibatch SGD, and plots the loss and held-out accuracy. It reseeds right before it builds the model, so this stage does not depend on what earlier stages consumed from the random stream.

```python
D = X_train.shape[1]     # 64 for the scikit-learn digits (8x8 images)
H = 64                   # you can try other sizes: 32, 128 etc.
C = num_classes          # 10 digits
EPOCHS = 500

# Give this stage its own starting point: fresh weights, fresh shuffle stream.
np.random.seed(42)
model = MLP(in_dim=D, hidden_dim=H, out_dim=C, nonlin="relu")

lr = 0.01
batch = 128
losses_mlp = []
accs_mlp = []

for epoch in range(EPOCHS):
    perm = np.random.permutation(X_train.shape[0])  # shuffle the training data
    X_shuf, Y_shuf = X_train[perm], Y_train[perm]
    for i in range(0, X_train.shape[0], batch):
        Xb = X_shuf[i:i+batch]
        Yb = Y_shuf[i:i+batch]

        logits, h = model.forward(Xb)   # logits shape: (batch, C)
        probs = softmax(logits)

        loss = cross_entropy(probs, Yb)
        losses_mlp.append(loss)

        dyhat = softmax_cross_entropy_backward(probs, Yb)
        _ = model.backward(dyhat, h)

        for layer in (model.l1, model.l2):
            layer.W -= lr * layer.dW
            layer.b -= lr * layer.db

    probs_all, _ = model.forward(X_val)
    pred = probs_all.argmax(axis=1)
    acc = (pred == y_val).mean()
    accs_mlp.append(acc)

print(f"held-out accuracy: first epoch {accs_mlp[0]:.4f}, final epoch {accs_mlp[-1]:.4f}")
plot_series(range(len(losses_mlp)), losses_mlp, title="Digits MLP: loss over steps")
plot_series(range(len(accs_mlp)), accs_mlp, title="Digits MLP: held-out accuracy")
```

**You should see:** the loss falling and the held-out accuracy rising from about `0.51` to about `0.97`.

**Checkpoints:**

1. Derive the fused softmax and cross-entropy gradient to justify `softmax_cross_entropy_backward`.
2. Try different `H` and learning rates. How do the training curves change?

### Stage 6: The same idea in TensorFlow

Run this version of the credit score model. It uses `Dense` with an L2 regularizer, and prints the weights in standardized and original units. Compare them with your Stage 4 weights. In Colab, use the TensorFlow already installed there, with no version pins. For a local install, TensorFlow needs `numpy==1.26.4` together with `tensorflow-cpu==2.16.1`; a newer NumPy with that TensorFlow fails to import.

```python
import tensorflow as tf

np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)


def standardize_features(X):
    """Standardize columns to zero mean / unit variance. Returns X_std, mu, sigma."""
    mu = X.mean(axis=0, keepdims=True)
    sigma = X.std(axis=0, keepdims=True) + 1e-8
    Xn = (X - mu) / sigma
    return Xn, mu, sigma


def unstandardize_linear_weights(W_std, b_std, mu, sigma):
    """Convert weights learned on standardized features back to original units."""
    W_orig = W_std / sigma.ravel()
    b_orig = b_std - np.sum(W_std * (mu.ravel() / sigma.ravel()))
    return W_orig, b_orig


feature_names = ["utilization", "age", "late_payments"]
X = np.array([
    [0.10, 45, 0],
    [0.90, 22, 3],
    [0.40, 31, 1],
    [0.20, 52, 0],
    [0.70, 28, 2],
], dtype=float)
y = np.array([720, 580, 660, 740, 610], dtype=float).reshape(-1, 1)
Xn, mu, sigma = standardize_features(X)

lam = 1e-2  # try 0, 1e-2, 1e-1
model_tf = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(Xn.shape[1],)),
    tf.keras.layers.Dense(
        units=1,
        activation=None,
        use_bias=True,
        kernel_regularizer=tf.keras.regularizers.L2(lam)
    )
])
model_tf.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=0.1),
    loss="mse"
)


class LossHistory(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.losses = []

    def on_epoch_end(self, epoch, logs=None):
        self.losses.append(float(logs["loss"]))


history_cb = LossHistory()
EPOCHS = 1000
model_tf.fit(Xn, y, epochs=EPOCHS, verbose=0, callbacks=[history_cb])
plot_series(range(1, EPOCHS + 1), history_cb.losses, title=f"Credit score with L2 (lambda {lam})")

W_std_tf, b_std_tf = model_tf.layers[0].get_weights()
W_std = W_std_tf[:, 0].copy()
b_std = float(b_std_tf[0])

print("\nWeights on standardized features:")
for name, w in zip(feature_names, W_std):
    print(f"  {name:>14s}: {w:+.6f}")
print(f"  {'bias':>14s}: {b_std:+.6f}")

W_orig, b_orig = unstandardize_linear_weights(W_std, b_std, mu, sigma)
print("\nWeights in original feature units:")
for name, w in zip(feature_names, W_orig):
    print(f"  {name:>14s}: {w:+.6f} points per unit of {name}")
print(f"  {'bias':>14s}: {b_orig:+.6f}")

order = np.argsort(-np.abs(W_std))
print("\nFeature influence ranking (by |weight| on standardized features):")
for k in order:
    direction = "positive" if W_std[k] >= 0 else "negative"
    print(f"  {feature_names[k]:>14s}: |w|={abs(W_std[k]):.6f}  direction={direction}")

def predict_raw(features_row):
    x_row = np.array(features_row, dtype=float).reshape(1, -1)
    x_row_std = (x_row - mu) / sigma
    return model_tf.predict(x_row_std, verbose=0)[0, 0]

p1 = [0.30, 21, 0]
p2 = [0.30, 65, 0]
y1 = predict_raw(p1)
y2 = predict_raw(p2)
print("\nExample predictions (higher is better):")
print(f"  Person A {p1}: predicted score = {y1:.2f}")
print(f"  Person B {p2}: predicted score = {y2:.2f}")

y1_alt = float(np.dot(W_orig, np.array(p1)) + b_orig)
y2_alt = float(np.dot(W_orig, np.array(p2)) + b_orig)
print("Check (closed form with original-unit weights):")
print(f"  Person A: {y1_alt:.2f} | Person B: {y2_alt:.2f}")
```

**You should see:** standardized weights near `-16.8`, `+29.8`, `-15.8` with bias near `+662`, and the closed-form predictions about `648` and `766` matching `model.predict`.

### Stage 7 (optional practice): Your own network

This stage is optional practice, worth 0 points with no due date: [Your own network]({{ site.baseurl }}/Assignments/NeuralNetPractice). Follow the same standard as the other practice pages: the code runs, and you record what you see.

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

1. Code for all stages: the filled-in starter notebook.
2. A short report (Markdown or PDF) that answers the checkpoints and says what each added component buys you: depth, nonlinearity, regularization, minibatching, and softmax with cross-entropy.
3. Plots: training loss for each stage, and accuracy over epochs for the digits classifier.
4. The Stage 6 TensorFlow output (training curve and printed weights).

Name files so they say whose work they are and which assignment, using the same convention as your other course files. Keep the names `Linear`, `ReLU`, `Tanh`, `MLP`, `forward`, `backward`, `dW` and `db` where the code uses them. Leave out downloaded datasets, model checkpoints, virtual environments, `__pycache__`, `.ipynb_checkpoints`, and OS and IDE files (`.DS_Store`, `.idea`, `.vscode`). If you submit a Git repository, add a `.gitignore` for them.

## How It Is Graded

The rubric has a row for each stage, one for the short report, then rows for on time, logistics, documentation, files, organization, naming and use of first-draft feedback. Code rows are checked by the tests the stage gives you (shape checks, finite differences, the mini-checks). Report rows ask you to cite a plot or number from your own run.

## Self-Check

- [ ] Stage 1 is run, and its checkpoints are answered.
- [ ] `Linear.backward` and `MLP.backward` pass a finite-difference check on a tiny case.
- [ ] Every mini-check (ReLU, L2 gradient, cross-entropy) prints what the comment expects.
- [ ] You tried more than one `H` and learning rate in Stage 5.3.
- [ ] The notebook runs top to bottom, and the ZIP holds only the required items.
