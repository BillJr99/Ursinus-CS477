<!--
author:   William M. Mongan
language: en
narrator: US English Male

comment: Render with https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-neuralnets-practice.md

import: https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md

link:   https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-4
        https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap

-->

# Neural Networks: Practice and Going Further

This deck goes with the in-class [Neural Networks](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-neuralnets.md) slides. Work through it after class, at your own pace: the full backpropagation derivation, the by-hand worked examples, the regularization gradients, the Colab notebooks, and the notes on CNNs and RNNs. Attempt the by-hand examples before the neural network lab.

## Tensors

[![Tensors for Neural Networks, Clearly Explained!!! (StatQuest)](https://img.youtube.com/vi/L35fFDpwIM4/0.jpg)](https://www.youtube.com/watch?v=L35fFDpwIM4)

*Video summary (text equivalent):* StatQuest explains that a "tensor" in deep learning is just an $n$-dimensional array (scalar, vector, matrix, and up), plus the GPU storage and automatic differentiation that frameworks attach to it. It is bookkeeping, not exotic mathematics.

## Build It Yourself: *Neural Networks: Zero to Hero*

The videos below are from Andrej Karpathy's [*Neural Networks: Zero to Hero*](https://github.com/karpathy/nn-zero-to-hero) series (MIT licensed), vendored into this repository at `files/nn-zero-to-hero`. Where the sections above *derive* backpropagation, these *build* it  -  every line typed out, no framework magic. Lecture 1 is the single best companion to this module; watch it alongside Section 5 (Backpropagation) and the XOR estimator assignment.

[![The spelled-out intro to neural networks and backpropagation: building micrograd (Andrej Karpathy)](https://img.youtube.com/vi/VMj-3S1tku0/0.jpg)](https://www.youtube.com/watch?v=VMj-3S1tku0)

*Video summary (text equivalent):* Karpathy builds a scalar-valued automatic-differentiation engine from nothing. A `Value` object remembers which operation produced it and which values fed into it, so the expression graph records itself as you compute; each node then knows its own local derivative, and the chain rule is applied backward through the graph in topological order. Having built that machinery, he wires the same `Value` objects into a small multilayer perceptron and trains it  -  demonstrating that "backpropagation" is precisely the bookkeeping our $\delta^{(\ell)}$ recursion describes, and that PyTorch's `.backward()` is this same idea at scale.

[![Building makemore Part 2: MLP (Andrej Karpathy)](https://img.youtube.com/vi/TCH_1BHY58I/0.jpg)](https://youtu.be/TCH_1BHY58I)

*Video summary (text equivalent):* Implements the Bengio et al. (2003) character-level MLP: an embedding lookup table, a hidden `tanh` layer, and a softmax output trained on cross-entropy. Along the way it covers the practical machinery this module's assignments need  -  minibatching, finding a workable learning rate by sweeping it, and splitting data into train/dev/test to tell overfitting from underfitting.

[![Building makemore Part 3: Activations & Gradients, BatchNorm (Andrej Karpathy)](https://img.youtube.com/vi/P6sfmUTpUmc/0.jpg)](https://youtu.be/P6sfmUTpUmc)

*Video summary (text equivalent):* Shows *why* a badly initialized network fails to train: oversized initial weights saturate `tanh`, the local derivative $\phi'(z)$ goes to zero, and gradients die on the way back. Karpathy diagnoses this by plotting histograms of activations and gradients layer by layer, fixes it with Kaiming-style initialization scaling, and then introduces batch normalization as a way to keep each layer's pre-activations well-conditioned during training.

[![Building makemore Part 4: Becoming a Backprop Ninja (Andrej Karpathy)](https://img.youtube.com/vi/q8SA3rM6ckI/0.jpg)](https://youtu.be/q8SA3rM6ckI)

*Video summary (text equivalent):* Deletes `loss.backward()` and backpropagates the entire two-layer MLP by hand  -  through cross-entropy, batch normalization, the matrix multiplies, `tanh`, and the embedding lookup  -  checking each hand-derived gradient against the framework's. This is the same exercise as the shape-matching derivations in Section 5, done end-to-end on a real network, and it is the fastest way to make the $(B, k)$ bookkeeping stop feeling arbitrary.

---


### Backprop Equations Collected (Back Substitution)

We can now substitute each derivative into the next step, eliminating all partial derivative symbols. This produces a single sequence of explicit update rules.

**Step 1: Loss gradient w.r.t. output activations**

$$
\frac{\partial L}{\partial A_2} = \frac{2}{No}(A_2 - Y)
$$

**Step 2: Backprop through output sigmoid**

$$
\frac{\partial L}{\partial Z_2} = \Big(\tfrac{2}{No}(A_2 - Y)\Big) \odot \big(A_2 (1 - A_2)\big)
$$

**Step 3: Gradients for $W_2, b_2$**

$$
\frac{\partial L}{\partial W_2} = A_1^\top \Big( \Big(\tfrac{2}{No}(A_2 - Y)\Big) \odot (A_2(1-A_2)) \Big)
$$

$$
\frac{\partial L}{\partial b_2} = \sum_{i=1}^N \Big( \Big(\tfrac{2}{No}(A_{2,i:} - Y_{i:})\Big) \odot (A_{2,i:}(1-A_{2,i:})) \Big)
$$

**Step 4: Backprop to hidden activations**

$$
\frac{\partial L}{\partial A_1} = \Big( \Big(\tfrac{2}{No}(A_2 - Y)\Big) \odot (A_2(1-A_2)) \Big) W_2^\top
$$

**Step 5: Hidden sigmoid**

$$
\frac{\partial L}{\partial Z_1} = \Big( \Big( \Big(\tfrac{2}{No}(A_2 - Y)\Big) \odot (A_2(1-A_2)) \Big) W_2^\top \Big) \odot (A_1(1-A_1))
$$

**Step 6: Gradients for $W_1, b_1$**

$$
\frac{\partial L}{\partial W_1} = X^\top \Big( \Big( \Big(\tfrac{2}{No}(A_2 - Y)\Big) \odot (A_2(1-A_2)) \Big) W_2^\top \odot (A_1(1-A_1)) \Big)
$$

$$
\frac{\partial L}{\partial b_1} = \sum_{i=1}^N \Big( \Big( \Big(\tfrac{2}{No}(A_{2,i:} - Y_{i:})\Big) \odot (A_{2,i:}(1-A_{2,i:})) \Big) W_2^\top \odot (A_{1,i:}(1-A_{1,i:})) \Big)
$$

**Key Idea:**

- This substitution eliminates intermediate symbols like $\tfrac{\partial L}{\partial A}$ and $\tfrac{\partial L}{\partial Z}$.
- It reveals the full dependency of the parameter gradients on inputs $X$, hidden activations $A_1$, outputs $A_2$, and the targets $Y$.

---

### Code and Backpropagation Side-by-Side

**Forward pass:**

```python
z1 = X @ W1 + b1   # Z1 = XW1 + b1
```

$$
Z_1 = X W_1 + b_1
$$

```python
a1 = sigmoid(z1)   # A1 = σ(Z1)
```

$$
A_1 = \sigma(Z_1)
$$

```python
z2 = a1 @ W2 + b2  # Z2 = A1W2 + b2
```

$$
Z_2 = A_1 W_2 + b_2
$$

```python
a2 = sigmoid(z2)   # A2 = σ(Z2)
```

$$
A_2 = \sigma(Z_2)
$$

**Loss:**

```python
loss = np.mean((a2 - y)**2)
```

$$
L = \frac{1}{No} \sum_{i=1}^N \sum_{k=1}^o (A_{2,ik} - Y_{ik})^2
$$

**Backward pass (output layer):**

```python
dloss_da2 = 2 * (a2 - y) / y.shape[0]
```

$$
\frac{\partial L}{\partial A_2} = \frac{2}{No}(A_2 - Y)
$$

```python
dloss_dz2 = dloss_da2 * sigmoid_deriv(z2)
```

$$
\frac{\partial L}{\partial Z_2} = \frac{\partial L}{\partial A_2} \odot \sigma'(Z_2)
$$

**Gradients for $W_2, b_2$:**

```python
dloss_dW2 = a1.T @ dloss_dz2
```

$$
\frac{\partial L}{\partial W_2} = A_1^\top \frac{\partial L}{\partial Z_2}
$$

```python
dloss_db2 = np.sum(dloss_dz2, axis=0, keepdims=True)
```

$$
\frac{\partial L}{\partial b_2} = \sum_{i=1}^N \left( \frac{\partial L}{\partial Z_2} \right)_{i,:}
$$

**Backprop to hidden layer:**

```python
dloss_da1 = dloss_dz2 @ W2.T
```

$$
\frac{\partial L}{\partial A_1} = \frac{\partial L}{\partial Z_2} W_2^\top
$$

```python
dloss_dz1 = dloss_da1 * sigmoid_deriv(z1)
```

$$
\frac{\partial L}{\partial Z_1} = \frac{\partial L}{\partial A_1} \odot \sigma'(Z_1)
$$

**Gradients for $W_1, b_1$:**

```python
dloss_dW1 = X.T @ dloss_dz1
```

$$
\frac{\partial L}{\partial W_1} = X^\top \frac{\partial L}{\partial Z_1}
$$

```python
dloss_db1 = np.sum(dloss_dz1, axis=0, keepdims=True)
```

$$
\frac{\partial L}{\partial b_1}
\;=\;
\mathbf{1}^\top \frac{\partial L}{\partial Z_1},
\qquad
\mathbf{1}\in\mathbb{R}^{N\times 1}.
$$

**Key idea:**
- Each Python line directly corresponds to one of the derived mathematical gradient formulas.
- Placing code beside math makes explicit how theory maps to implementation.

---

## The Artificial Neuron & Activation Functions

**Neuron**: $z = w^\top x + b$, $a = \sigma(z)$

- **Sigmoid**: $\sigma(z)=1/(1+e^{-z})$. Pros: smooth probability-like output. Cons: saturation, vanishing gradients.
- **Tanh**: zero-centered; also saturates.
- **ReLU**: $\max(0,z)$; sparse activations; can "die".
- **Leaky/Parametric ReLU, GELU**: mitigate dead ReLUs and improve gradient flow.
- **Softmax** for multiclass probabilities: $p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$.

**Universal Approximation**: A single hidden layer with a non-polynomial activation can approximate continuous functions on compact sets to arbitrary precision (Cybenko, 1989; Hornik, 1991).

---

## Full Derivation: Linear Model Forward & Backprop (with Regularization)

We consider a simple linear hypothesis:  

$$
\hat{y}_i = w x_i + b
$$

with true labels $y_i$.  

The per-sample **squared error loss** is:

$$
L_i = \tfrac{1}{2}(y_i - \hat{y}_i)^2
$$

and the empirical risk (over $n$ samples) with **$\ell_2$ regularization** is:

$$
\mathcal{L}(w,b) = \frac{1}{n}\sum_{i=1}^n \tfrac{1}{2}(y_i - (w x_i + b))^2 + \frac{\lambda}{2}\|w\|_2^2
$$

---

### Forward Pass

1. Compute prediction: $\hat{y}_i = w x_i + b$  
2. Compute error: $e_i = y_i - \hat{y}_i$  
3. Compute loss: $L_i = \tfrac{1}{2} e_i^2$  

---

### Backward Pass (Gradients)

1. Derivative wrt prediction:  
$$
\frac{\partial L_i}{\partial \hat{y}_i} = \hat{y}_i - y_i
$$

2. Derivatives wrt parameters (averaged over $n$):  
$$
\frac{\partial \mathcal{L}}{\partial w} = \frac{1}{n}\sum_{i=1}^n (\hat{y}_i - y_i)x_i + \lambda w
$$

$$
\frac{\partial \mathcal{L}}{\partial b} = \frac{1}{n}\sum_{i=1}^n (\hat{y}_i - y_i)
$$

---

## Calculus of Error: From Prediction Error to Loss

**Forward (data → prediction → error → loss)**

- **Prediction** (regression example): $\hat{y} = f_\theta(x)$  
- **Per-sample error**: $e = \hat{y} - y$  
- **Loss** (MSE): $L = \tfrac{1}{2} e^2 = \tfrac{1}{2}(\hat{y}-y)^2$

**Why the $\tfrac{1}{2}$?**  
It cancels the 2 in the derivative: $\frac{\partial L}{\partial \hat{y}} = \hat{y}-y$.

**Mini-batch (size $B$):**  
$\displaystyle \mathcal{L} = \frac{1}{B}\sum_{i=1}^B \tfrac{1}{2}(\hat{y}_i - y_i)^2$

**Key idea:** “Error” is a *numerical discrepancy* ($\hat{y}-y$); the *loss* is a scalar objective that aggregates those discrepancies and is differentiable.

**Notes:**  
Emphasize that we only need $\frac{\partial \mathcal{L}}{\partial \hat{y}}$ to start backprop; everything else follows from the chain rule.

---

## Calculus of Error: The Chain Rule as a Computation Graph

**One-hidden-layer MLP (vectorized):**  

- $z^{(1)} = W^{(1)} x + b^{(1)}$  
- $h = \sigma\!\left(z^{(1)}\right)$  
- $z^{(2)} = W^{(2)} h + b^{(2)}$  
- $\hat{y} = z^{(2)}$  (regression) or logits for classification

**Chain rule structure (backward):**  

- Start with $\displaystyle \frac{\partial \mathcal{L}}{\partial \hat{y}}$  
- Propagate to each parent using Jacobians:  
  $\displaystyle \frac{\partial \mathcal{L}}{\partial z^{(2)}} = \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z^{(2)}}$  

  $\displaystyle \frac{\partial \mathcal{L}}{\partial W^{(2)}} = \frac{\partial \mathcal{L}}{\partial z^{(2)}} \, h^\top$  

  $\displaystyle \frac{\partial \mathcal{L}}{\partial b^{(2)}} = \frac{\partial \mathcal{L}}{\partial z^{(2)}}$  

  $\displaystyle \frac{\partial \mathcal{L}}{\partial h} = (W^{(2)})^\top \frac{\partial \mathcal{L}}{\partial z^{(2)}}$  
  $\displaystyle \frac{\partial \mathcal{L}}{\partial z^{(1)}} = \left(\frac{\partial \mathcal{L}}{\partial h}\right)\odot \sigma'\!\left(z^{(1)}\right)$  

  $\displaystyle \frac{\partial \mathcal{L}}{\partial W^{(1)}} = \frac{\partial \mathcal{L}}{\partial z^{(1)}} \, x^\top$  

  $\displaystyle \frac{\partial \mathcal{L}}{\partial b^{(1)}} = \frac{\partial \mathcal{L}}{\partial z^{(1)}}$

**Batch dimension:** replace outer products by batch sums/means.

**Implementation:**  
You will implement this math in `Linear.backward` and `MLP.backward` function implementations. Notice how caches (`z`, `h`) make these Jacobians cheap.

---

## Calculus of Error  -  The Cancellation, Step by Step

**Setup (per sample):**  

Let
- $z^{(1)} = W^{(1)} x + b^{(1)}$, $h = \sigma(z^{(1)})$  
- $z^{(2)} = W^{(2)} h + b^{(2)}$, $\hat{y} = z^{(2)}$  (regression)  
- $L = \tfrac{1}{2}(\hat{y} - y)^2$

**Derivative wrt prediction (why the $\tfrac{1}{2}$ “disappears”):**

$$
\begin{aligned}
\frac{\partial L}{\partial \hat{y}}
  &= \frac{\partial}{\partial \hat{y}} \left[\tfrac{1}{2}(\hat{y} - y)^2\right] \\
  &= \tfrac{1}{2}\cdot 2(\hat{y} - y)\cdot \frac{\partial (\hat{y}-y)}{\partial \hat{y}}
   \quad \text{(chain rule)} \\
  &= (\hat{y} - y)\cdot 1 \\
  &= \boxed{\hat{y} - y}
\end{aligned}
$$

**Cancellation:** the factor $2$ from the square cancels the leading $\tfrac{1}{2}$.

```python
# Code mapping (per-sample or batch)
# Assume shapes: yhat, y -> (B, k)
err = yhat - y                 # residuals
dYhat = (1.0 / B) * err        # ∂L/∂ŷ = (1/B)(ŷ - y) for MSE with 1/2
```

**Implementation:**  
Make the sign flip explicit if you differentiate $(y-\hat{y})^2$ directly:

$$
\frac{\partial}{\partial \hat{y}}\tfrac{1}{2}(y-\hat{y})^2
= \tfrac{1}{2}\cdot 2(y-\hat{y})\cdot(-1)=\hat{y}-y
$$

---

## Vectorized Mini-Batch MSE (Shapes & Scaling)

For a batch of size $B$ with $\hat{Y},Y\in\mathbb{R}^{B\times k}$:
$$
\mathcal{L}=\frac{1}{B}\sum_{i=1}^B \tfrac{1}{2}\|\hat{y}_i - y_i\|_2^2
\quad\Rightarrow\quad
\frac{\partial \mathcal{L}}{\partial \hat{Y}}
= \frac{1}{B}(\hat{Y}-Y)
$$
- **Residuals:** $E=\hat{Y}-Y$  
- **Gradient wrt predictions:** $G_{\hat{Y}}=\frac{1}{B}E$ has the **same shape** as $\hat{Y}$.

**Common pitfall:** If you define MSE *without* $\tfrac{1}{2}$, you’ll carry an extra factor of $2$ in $\partial \mathcal{L}/\partial \hat{Y}$.

```python
# Batch-aware derivative with explicit shapes
B = Y.shape[0]
E = Yhat - Y               # (B, k)
dYhat = (1.0 / B) * E      # (B, k)
```

---

## Backprop Through the Output Affine (Regression)

Let $z^{(2)}=W^{(2)}h+b^{(2)}$ and $\hat{Y}=z^{(2)}$ (identity). With $G_{\hat{Y}}=\frac{1}{B}(\hat{Y}-Y)$:

- Since $\hat{Y}=z^{(2)}$, $\dfrac{\partial \mathcal{L}}{\partial z^{(2)}} = G_{\hat{Y}}$
- Parameter gradients (using batch matrix calculus):

$$
\boxed{\; \frac{\partial \mathcal{L}}{\partial W^{(2)}} = \left(\frac{\partial \mathcal{L}}{\partial z^{(2)}}\right)^\top h \;}
\qquad
\boxed{\; \frac{\partial \mathcal{L}}{\partial b^{(2)}} = \sum_{i=1}^B \left(\frac{\partial \mathcal{L}}{\partial z^{(2)}}\right)_i \;}
$$

- Downstream to hidden activations:

$$
\boxed{\; \frac{\partial \mathcal{L}}{\partial h} = \left(\frac{\partial \mathcal{L}}{\partial z^{(2)}}\right)\, (W^{(2)}) \;}
$$

*(Check shapes: if $W^{(2)}\in\mathbb{R}^{k\times m}$, then $h\in\mathbb{R}^{B\times m}$ and $z^{(2)}\in\mathbb{R}^{B\times k}$.)*

```python
# Linear layer backward that matches your lab skeleton
class Linear:
    def __init__(self, in_dim, out_dim):
        # W: (out_dim, in_dim), b: (out_dim,)
        self.W = None
        self.b = None
        self.x = None
        self.dW = None
        self.db = None

    def forward(self, x):
        # Cache input for backward
        self.x = x                    # (B, in_dim)
        out = x @ self.W.T + self.b   # (B, out_dim)
        return out

    def backward(self, dout):
        # dout: (B, out_dim) ≡ ∂L/∂z where z = x @ W^T + b
        self.dW = dout.T @ self.x                # (out_dim, in_dim)
        self.db = dout.sum(axis=0)               # (out_dim,)
        dx = dout @ self.W                       # (B, in_dim)
        return dx
```

**Implementation:**  
If you store $h$ row-wise, the compact vectorized forms are

$\,\partial \mathcal{L}/\partial W^{(2)} = (G_{\hat{Y}})^\top h$ and

$\,\partial \mathcal{L}/\partial b^{(2)} = \text{row-sum}(G_{\hat{Y}})$.

---

## Backprop Through the Nonlinearity and First Affine

With $z^{(1)}=W^{(1)}x+b^{(1)}$, $h=\sigma(z^{(1)})$:

1) **Through activation (elementwise):**

$$
\boxed{\; \frac{\partial \mathcal{L}}{\partial z^{(1)}} =
\left(\frac{\partial \mathcal{L}}{\partial h}\right)\odot \sigma'\!\left(z^{(1)}\right) \;}
$$

2) **First affine parameters:**

$$
\boxed{\; \frac{\partial \mathcal{L}}{\partial W^{(1)}} =
\left(\frac{\partial \mathcal{L}}{\partial z^{(1)}}\right)^\top x \;}
\qquad
\boxed{\; \frac{\partial \mathcal{L}}{\partial b^{(1)}} =
\sum_{i=1}^B \left(\frac{\partial \mathcal{L}}{\partial z^{(1)}}\right)_i \;}
$$
(Optionally, propagate to inputs: $\frac{\partial \mathcal{L}}{\partial x} =
\left(\frac{\partial \mathcal{L}}{\partial z^{(1)}}\right) W^{(1)}$.)

**Activation derivatives (per element):**

- ReLU: $\sigma'(z)=\mathbf{1}_{\{z>0\}}$
- $\tanh$: $\sigma'(z)=1-\tanh^2(z)$

```python
import numpy as np

def relu(x):
    return np.maximum(0, x)

def relu_backward(z, dout):
    grad = np.zeros_like(dout)
    grad[z > 0] = dout[z > 0]
    return grad

def tanh(x):
    return np.tanh(x)

def tanh_backward(z, dout):
    return dout * (1 - np.tanh(z)**2)
```

---

## End-to-End Pseudocode

```text
# Forward
z1 = W1 x + b1
h  = σ(z1)
z2 = W2 h + b2
ŷ  = z2                 # or softmax(z2) for classification
L  = loss(ŷ, y)         # MSE or CE

# Backward
gŷ  = dL/dŷ             # (ŷ - y) for MSE; (p - y) for softmax+CE
gz2 = gŷ * dŷ/dz2       # 1 for regression; identity under fused CE
gW2 = gz2 hᵀ
gb2 = gz2
gh  = W2ᵀ gz2
gz1 = gh ⊙ σ′(z1)
gW1 = gz1 xᵀ
gb1 = gz1

# (optional) add regularization grads to gW1, gW2
# Update: W ← W - η * gW ; b ← b - η * gb
# Checklist for debugging:
# 1) Shapes line up? 
# 2) Loss decreases on a tiny batch? 
# 3) Finite-difference spot checks pass? 
# 4) Learning rate small enough to avoid divergence?
```

```python
# Forward
z1 = l1.forward(X)          # caches X
h  = relu(z1)               # or tanh(z1)
z2 = l2.forward(h)          # caches h
Yhat = z2                   # regression identity
L = np.mean(0.5 * (Yhat - Y)**2)

# Backward
B = X.shape[0]
dYhat = (Yhat - Y) / B
dh = l2.backward(dYhat)     # fills l2.dW, l2.db
dz1 = relu_backward(z1, dh) # or tanh_backward
_  = l1.backward(dz1)       # fills l1.dW, l1.db

# Update (SGD)
for layer in (l1, l2):
    layer.W -= lr * layer.dW
    layer.b -= lr * layer.db
```

**Reflection:**
Compare ReLU vs. tanh and relate to gradient flow.

---

### Toy Example

Suppose we have one data point: $(x=2, y=5)$ with initial guess $w=1$, $b=0$, and $\lambda=0.1$.

- Forward:
  $$
  \hat{y} = 1\cdot 2 + 0 = 2
  $$
  $$
  e = 5 - 2 = 3
  $$
  $$
  L = \tfrac{1}{2}(3^2) = 4.5
  $$

- Backward:
  $$
  \frac{\partial L}{\partial w} = (2 - 5)(2) + 0.1\cdot 1 = -6 + 0.1 = -5.9
  $$
  $$
  \frac{\partial L}{\partial b} = (2 - 5) = -3
  $$

A gradient descent step (learning rate $\eta=0.1$):

$$
w \leftarrow w - \eta(-5.9) = 1 + 0.59 = 1.59,\quad b \leftarrow 0 - \eta(-3) = 0.3
$$

---

### Regularization Comparison

- **$\ell_2$ (Weight Decay):**
  - Penalizes large weights via $\lambda\|w\|^2$.
  - Encourages small, distributed weights.
  - Smooths the hypothesis space.

- **Dropout:**
  - Randomly “drops” units (and their connections) during training.
  - Prevents co-adaptation of features.
  - At test time, full network is used with rescaled weights.

- **Early Stopping:**
  - Monitors validation loss and halts training when it begins to increase.
  - Acts as implicit regularization: avoids overfitting even without explicit penalties.

**Key difference**:  
- $\ell_2$ changes the objective function.  
- Dropout changes the training dynamics.  
- Early stopping changes the training procedure.

---

## Calculus of Error: Regression vs. Classification

**Regression (MSE):**  

$\displaystyle \frac{\partial \mathcal{L}}{\partial \hat{y}} = \hat{y} - y$

**Classification (Softmax + Cross-Entropy):**  
- logits: $z \in \mathbb{R}^C$  
- softmax: $\displaystyle p_c = \frac{e^{z_c}}{\sum_j e^{z_j}}$  
- CE loss: $\displaystyle \mathcal{L} = -\sum_{c=1}^C y_c \log p_c$

**Fused gradient (key identity):**  

$\displaystyle \frac{\partial \mathcal{L}}{\partial z} = p - y$  *(already averaged over batch when you divide by $B$)*

**Takeaway:** For CE with softmax, you don’t need to code a separate softmax Jacobian; the fused derivative is numerically stable and simple.

**Implementation:**  
Derive $ \partial \mathcal{L}/\partial z = p - y$ from $\partial \log \mathrm{softmax} = I - \mathbf{1}p^\top$. Connect to lab code where students fill `softmax_cross_entropy_backward`.

---

## Calculus of Error: Regularization as Gradient Shaping

**$\ell_2$ (weight decay):** $\displaystyle \mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + \frac{\lambda}{2}\sum_\ell \|W^{(\ell)}\|_2^2$

**Gradients:**  

$\displaystyle \frac{\partial \mathcal{L}_{\text{total}}}{\partial W^{(\ell)}} = \frac{\partial \mathcal{L}_{\text{data}}}{\partial W^{(\ell)}} + \lambda\,W^{(\ell)}$

**Interpretation:**  
- Adds a *shrinking* term that discourages large weights.  
- Increases bias, reduces variance; often improves generalization.

**Dropout:** modifies training dynamics (stochastic subnets) rather than adding a deterministic penalty.  
**Early stopping:** acts like implicit regularization by halting before overfit.

**Implementation:**
`lin.dW += 2*lam*lin.W` or its averaged variant, and discuss scaling conventions (with/without $\tfrac{1}{2}$).

---

## Notebook Overview: Linear Function Estimator (Single-Layer)

**What the code does**

- Generates synthetic linear data $y = a^\star x + b^\star + \epsilon$.
- Defines a single-layer linear model $\hat{y} = w x + b$ (no hidden layer).
- Uses MSE loss and gradient descent/Adam to recover $w,b$.
- Plots training loss and compares learned vs. true line.

**Math performed**

- Forward: $\hat{y}_i = w x_i + b$  
- Loss: $ \mathcal{L} = \frac{1}{n}\sum_i (y_i - \hat{y}_i)^2 $  
- Gradients:
  $$
  \frac{\partial \mathcal{L}}{\partial w} = -\frac{2}{n}\sum_i x_i(y_i-\hat{y}_i),\qquad
  \frac{\partial \mathcal{L}}{\partial b} = -\frac{2}{n}\sum_i (y_i-\hat{y}_i)
  $$

**Key takeaways**

- Closed-form solution exists (OLS), but gradient descent sets up for neural nets.
- Visualizes convex loss surface and stable convergence with proper $\eta$.

---

## Chain Rule Derivative in Machine Learning  -  Summary

### Introduction
- Machine learning models are composed of layers.
- Each layer transforms the output of the previous one.
- To optimize parameters, we need gradients of composite functions.
- The **chain rule** states:
  $$
  \frac{dy}{dx} = \frac{df}{dg} \cdot \frac{dg}{dx}
  $$

---

### Step 1: Forward Pass
For a 2-input, 1-hidden-layer, 1-output network:

$$
a_1 = \sigma(W_1 x + b_1), \quad z = \sigma(W_2 a_1 + b_2)
$$

- $a_1$: hidden layer activations  
- $z$: final output  
- $\sigma$: sigmoid activation  

---

### Step 2: Loss Function
Using mean squared error (MSE):

$$
L = \tfrac{1}{2}(z - y)^2
$$

where $y$ is the true label.

---

### Step 3: Chain Rule for Gradients (Backpropagation)

#### (a) Loss w.r.t output
$$
\frac{\partial L}{\partial z} = z - y
$$

#### (b) Output w.r.t parameters
- With sigmoid derivative $\frac{dz}{du} = z(1-z)$:

$$
\frac{\partial z}{\partial W_2} = z(1-z) a_1^T
$$
$$
\frac{\partial z}{\partial b_2} = z(1-z)
$$

#### (c) Gradients of loss w.r.t parameters
By the chain rule:

$$
\frac{\partial L}{\partial W_2} = \frac{\partial L}{\partial z} \cdot \frac{\partial z}{\partial W_2}
$$
$$
\frac{\partial L}{\partial b_2} = \frac{\partial L}{\partial z} \cdot \frac{\partial z}{\partial b_2}
$$

---

### Step 4: Parameter Update
Gradient descent update rule:

$$
W_1 \leftarrow W_1 - \alpha \frac{\partial L}{\partial W_1}
$$
$$
b_1 \leftarrow b_1 - \alpha \frac{\partial L}{\partial b_1}
$$
$$
W_2 \leftarrow W_2 - \alpha \frac{\partial L}{\partial W_2}
$$
$$
b_2 \leftarrow b_2 - \alpha \frac{\partial L}{\partial b_2}
$$

---

### Applications of Chain Rule
- **Backpropagation**: Efficient error propagation layer by layer.
- **Gradient descent**: Computing gradients for parameter updates.
- **Automatic differentiation**: Used in TensorFlow, PyTorch.
- **RNNs**: Gradients propagated through time.
- **CNNs**: Gradients computed for convolutional filters.

---

### Example: PyTorch Implementation

```python
import torch
import torch.nn as nn

class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        self.hidden = nn.Linear(2, 2)
        self.output = nn.Linear(2, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        a1 = self.sigmoid(self.hidden(x))
        z = self.sigmoid(self.output(a1))
        return z
```
		
---	

## By-Hand Training of a 1-Hidden-Layer ReLU Network

** Fit $y = x^2 + 2x$ with Full-Batch Gradient Descent**

**Learning rate:** $\alpha = 0.05$ · **Training inputs:** $x \in \{-2,-1,0,1,2\}$

> This slide deck contains the **student worksheet** and a **fully worked answer key** (rounded to 2 decimals, with arithmetic shown).

---

### Learning Goals

- Translate a tiny neural network into explicit algebraic computations (forward and backward).
- Compute ReLU activations and use the subgradient convention $\mathrm{ReLU}'(0)=0$.
- Derive full-batch gradients from per-sample contributions.
- Apply parameter updates with a fixed learning rate $\alpha$.

---

### Problem Setup (Shared)

We fit a single-hidden-layer network with 2 hidden units and ReLU activation to the target $y = x^2 + 2x$ using full-batch gradient descent.

- **Hidden (2 units):** $ z_1 = W_1 x + b_1,\quad h = \mathrm{ReLU}(z_1) $
- **Output (scalar):** $ \hat{y} = W_2 h + b_2 $
- **Parameters:**  
  $ W_1=\begin{bmatrix} w_{11}\\ w_{21}\end{bmatrix},\; b_1=\begin{bmatrix} b_{11}\\ b_{21}\end{bmatrix},\; W_2=\begin{bmatrix} w_{2,1} & w_{2,2}\end{bmatrix},\; b_2\in\mathbb{R} $
- **Loss:** $ L = \tfrac{1}{2} \sum_s (y_s - \hat{y}_s)^2 $ with $\mathrm{ReLU}'(0)=0$.

**Suggested initialization (Iteration 0):**  
$W_1 = \begin{bmatrix}1\\-1\end{bmatrix},\; b_1 = \begin{bmatrix}0\\0\end{bmatrix},\; W_2 = [1,-1],\; b_2 = 0.$

---

### Part A  -  Student Worksheet (Parameters)

Fill in values after each update.

| Iter | $W_1$ | $b_1$ | $W_2$, $b_2$ |
|:---:|:--|:--|:--|
| 0 | $\begin{bmatrix}1\\-1\end{bmatrix}$ | $\begin{bmatrix}0\\0\end{bmatrix}$ | $[1,-1],\; 0$ |
| 1 |  |  |  |
| 2 |  |  |  |
| 3 |  |  |  |
| 4 |  |  |  |
| 5 |  |  |  |

---

### Part A  -  Student Worksheet (Forward Pass)

For each $x \in \{-2,-1,0,1,2\}$, compute and record:

| x | $y=x^2+2x$ | $z_1=W_1x+b_1$ | $h=\mathrm{ReLU}(z_1)$ | $\hat{y}=W_2 h + b_2$ | $e=\hat{y}-y$ |
|:--:|:--:|:--|:--|:--:|:--:|
| -2 |  |  |  |  |  |
| -1 |  |  |  |  |  |
| 0  |  |  |  |  |  |
| 1  |  |  |  |  |  |
| 2  |  |  |  |  |  |

---

### Part A  -  Student Worksheet (Gradients)

For each sample, compute step by step (use $\mathbf{1}_{z_1>0}$ for ReLU mask):

- $\partial W_2\big\rvert_s = e\, h^\top$  
- $\partial b_2\big\rvert_s = e$  
- compute $e W_2$, then $\delta(h) = (e W_2) \odot \mathbf{1}_{z_1>0}$  
- $\partial W_1\big\rvert_s = \delta(h)\, x$, $\partial b_1\big\rvert_s = \delta(h)$

Sum across samples to form the batch gradients, then update $\theta \leftarrow \theta - \alpha\, \nabla L$.

---

## Fully Worked Example

> Numbers are rounded to two decimals at the time they are shown, and those rounded values are propagated to subsequent steps.


---

### Iteration 0 → 1

**Forward pass (start of Iteration 0). Loss:** $L=22.00$.

| x | y | z1 | h | $\hat{y}$ | e |
|:--:|:--:|:--|:--|:--:|:--:|
| -2 | 0.00 | [-2.00, 2.00] | [0.00, 2.00] | -2.00 | -2.00 |
| -1 | -1.00 | [-1.00, 1.00] | [0.00, 1.00] | -1.00 | 0.00 |
| 0 | 0.00 | [0.00, 0.00] | [0.00, 0.00] | 0.00 | 0.00 |
| 1 | 3.00 | [1.00, -1.00] | [1.00, 0.00] | 1.00 | -2.00 |
| 2 | 8.00 | [2.00, -2.00] | [2.00, 0.00] | 2.00 | -6.00 |

**Per-sample gradients (2-dec rounding at each product):**

- *x = −2:* $e=-2.00$, $h=[0.00,2.00]$, $\mathbf{1}_{z>0}=[0,1]$  
  $\partial W_2|_s = e h = [−2.00\cdot 0.00, −2.00\cdot 2.00] = [0.00, −4.00]$  
  $\partial b_2|_s = e = −2.00$  
  $eW_2 = −2.00[1.00, −1.00] = [−2.00, 2.00]$  
  $\delta(h) = eW_2 \odot \mathbf{1}_{z>0} = [0.00, 2.00]$  
  $\partial W_1|_s = \delta(h) x = [0.00\cdot (−2), 2.00\cdot (−2)] = [0.00, −4.00]$  
  $\partial b_1|_s = [0.00, 2.00]$

- *x = −1:* $e=0.00$, $h=[0.00,1.00]$, $\mathbf{1}_{z>0}=[0,1]$  
  $\partial W_2|_s=[0.00,0.00],\; \partial b_2|_s=0.00$  
  $eW_2=[0.00,0.00],\; \delta(h)=[0.00,0.00]$  
  $\partial W_1|_s=[0.00,0.00],\; \partial b_1|_s=[0.00,0.00]$

- *x = 0:* $e=0.00$, $h=[0.00,0.00]$, $\mathbf{1}_{z>0}=[0,0]$  
  $\partial W_2|_s=[0.00,0.00],\; \partial b_2|_s=0.00$  
  $eW_2=[0.00,0.00],\; \delta(h)=[0.00,0.00]$  
  $\partial W_1|_s=[0.00,0.00],\; \partial b_1|_s=[0.00,0.00]$

- *x = 1:* $e=-2.00$, $h=[1.00,0.00]$, $\mathbf{1}_{z>0}=[1,0]$  
  $\partial W_2|_s=[−2.00,0.00],\; \partial b_2|_s=−2.00$  
  $eW_2=[−2.00,2.00],\; \delta(h)=[−2.00,0.00]$  
  $\partial W_1|_s=[−2.00,0.00],\; \partial b_1|_s=[−2.00,0.00]$

- *x = 2:* $e=-6.00$, $h=[2.00,0.00]$, $\mathbf{1}_{z>0}=[1,0]$  
  $\partial W_2|_s=[−12.00,0.00],\; \partial b_2|_s=−6.00$  
  $eW_2=[−6.00,6.00],\; \delta(h)=[−6.00,0.00]$  
  $\partial W_1|_s=[−12.00,0.00],\; \partial b_1|_s=[−6.00,0.00]$

**Batch sums:** $\partial W_2=[−14.00,−4.00],\; \partial b_2=−10.00,\; \partial W_1=[−14.00,−4.00],\; \partial b_1=[−8.00,2.00]$

**Update ($\alpha=0.05$):**  
$W_2^+=[1.00,−1.00]−0.05[−14.00,−4.00]=[1.70,−0.80]$,  
$b_2^+=0.00−0.05(−10.00)=0.50$  
$W_1^+=\begin{bmatrix}1\\−1\end{bmatrix}−0.05\begin{bmatrix}−14.00\\−4.00\end{bmatrix}=\begin{bmatrix}1.70\\−0.80\end{bmatrix}$,  
$b_1^+=\begin{bmatrix}0\\0\end{bmatrix}−0.05\begin{bmatrix}−8.00\\2.00\end{bmatrix}=\begin{bmatrix}0.40\\−0.10\end{bmatrix}$.

---

### Iteration 1 → 2

**Forward pass (start of Iteration 1). Loss:** $L=2.50$.

| x | y | z1 | h | $\hat{y}$ | e |
|:--:|:--:|:--|:--|:--:|:--:|
| -2 | 0.00 | [-3.00, 1.50] | [0.00, 1.50] | -0.70 | -0.70 |
| -1 | -1.00 | [-1.30, 0.70] | [0.00, 0.70] | -0.06 | 0.94 |
| 0 | 0.00 | [0.40, -0.10] | [0.40, 0.00] | 1.18 | 1.18 |
| 1 | 3.00 | [2.10, -0.90] | [2.10, 0.00] | 4.07 | 1.07 |
| 2 | 8.00 | [3.80, -1.70] | [3.80, 0.00] | 6.96 | -1.04 |

**Per-sample gradients:**

- *x=−2:* $e=−0.70$, $h=[0.00,1.50]$ → $\partial W_2|_s=[0.00,−1.05],\; \partial b_2|_s=−0.70$  
  $eW_2=−0.70[1.70,−0.80]=[−1.19,0.56]$ → $\delta(h)=[0.00,0.56]$  
  $\partial W_1|_s=[0.00,−1.12],\; \partial b_1|_s=[0.00,0.56]$

- *x=−1:* $e=0.94$, $h=[0.00,0.70]$ → $\partial W_2|_s=[0.00,0.66],\; \partial b_2|_s=0.94$  
  $eW_2=0.94[1.70,−0.80]=[1.60,−0.75]$ → $\delta(h)=[0.00,−0.75]$  
  $\partial W_1|_s=[0.00,0.75],\; \partial b_1|_s=[0.00,−0.75]$

- *x=0:* $e=1.18$, $h=[0.40,0.00]$ → $\partial W_2|_s=[0.47,0.00],\; \partial b_2|_s=1.18$  
  $eW_2=1.18[1.70,−0.80]=[2.01,−0.94]$ → $\delta(h)=[2.01,0.00]$  
  $\partial W_1|_s=[0.00,0.00],\; \partial b_1|_s=[2.01,0.00]$

- *x=1:* $e=1.07$, $h=[2.10,0.00]$ → $\partial W_2|_s=[2.25,0.00],\; \partial b_2|_s=1.07$  
  $eW_2=1.07[1.70,−0.80]=[1.82,−0.86]$ → $\delta(h)=[1.82,0.00]$  
  $\partial W_1|_s=[1.82,0.00],\; \partial b_1|_s=[1.82,0.00]$

- *x=2:* $e=−1.04$, $h=[3.80,0.00]$ → $\partial W_2|_s=[−3.95,0.00],\; \partial b_2|_s=−1.04$  
  $eW_2=−1.04[1.70,−0.80]=[−1.77,0.83]$ → $\delta(h)=[−1.77,0.00]$  
  $\partial W_1|_s=[−3.54,0.00],\; \partial b_1|_s=[−1.77,0.00]$

**Batch sums:** $\partial W_2=[−1.23,−0.39],\; \partial b_2=1.45,\; \partial W_1=[−1.72,−0.37],\; \partial b_1=[2.06,−0.19]$

**Update ($\alpha=0.05$):**  
$W_2^+=[1.76,−0.78],\; b_2^+=0.43,\; W_1^+=\begin{bmatrix}1.79\\−0.78\end{bmatrix},\; b_1^+=\begin{bmatrix}0.30\\−0.09\end{bmatrix}.$

---

### Iteration 2 → 3

**Forward pass (start of Iteration 2). Loss:** $L=2.01$.

| x | y | z1 | h | $\hat{y}$ | e |
|:--:|:--:|:--|:--|:--:|:--:|
| -2 | 0.00 | [-3.28, 1.47] | [0.00, 1.47] | -0.72 | -0.72 |
| -1 | -1.00 | [-1.49, 0.69] | [0.00, 0.69] | -0.11 | 0.89 |
| 0 | 0.00 | [0.30, -0.09] | [0.30, 0.00] | 0.96 | 0.96 |
| 1 | 3.00 | [2.09, -0.87] | [2.09, 0.00] | 4.11 | 1.11 |
| 2 | 8.00 | [3.88, -1.65] | [3.88, 0.00] | 7.26 | -0.74 |

**Per-sample gradients:**

- *x=−2:* $e=−0.72$, $h=[0.00,1.47]$ → $\partial W_2|_s=[0.00,−1.06],\; \partial b_2|_s=−0.72$  
  $eW_2=−0.72[1.76,−0.78]=[−1.27,0.56]$ → $\delta(h)=[0.00,0.56]$  
  $\partial W_1|_s=[0.00,−1.12],\; \partial b_1|_s=[0.00,0.56]$

- *x=−1:* $e=0.89$, $h=[0.00,0.69]$ → $\partial W_2|_s=[0.00,0.61],\; \partial b_2|_s=0.89$  
  $eW_2=0.89[1.76,−0.78]=[1.57,−0.69]$ → $\delta(h)=[0.00,−0.69]$  
  $\partial W_1|_s=[0.00,0.69],\; \partial b_1|_s=[0.00,−0.69]$

- *x=0:* $e=0.96$, $h=[0.30,0.00]$ → $\partial W_2|_s=[0.29,0.00],\; \partial b_2|_s=0.96$  
  $eW_2=0.96[1.76,−0.78]=[1.69,−0.75]$ → $\delta(h)=[1.69,0.00]$  
  $\partial W_1|_s=[0.00,0.00],\; \partial b_1|_s=[1.69,0.00]$

- *x=1:* $e=1.11$, $h=[2.09,0.00]$ → $\partial W_2|_s=[2.32,0.00],\; \partial b_2|_s=1.11$  
  $eW_2=1.11[1.76,−0.78]=[1.95,−0.87]$ → $\delta(h)=[1.95,0.00]$  
  $\partial W_1|_s=[1.95,0.00],\; \partial b_1|_s=[1.95,0.00]$

- *x=2:* $e=−0.74$, $h=[3.88,0.00]$ → $\partial W_2|_s=[−2.87,0.00],\; \partial b_2|_s=−0.74$  
  $eW_2=−0.74[1.76,−0.78]=[−1.30,0.58]$ → $\delta(h)=[−1.30,0.00]$  
  $\partial W_1|_s=[−2.60,0.00],\; \partial b_1|_s=[−1.30,0.00]$

**Batch sums:** $\partial W_2=[−0.26,−0.45],\; \partial b_2=1.50,\; \partial W_1=[−0.65,−0.43],\; \partial b_1=[2.34,−0.13]$

**Update ($\alpha=0.05$):**  
$W_2^+=[1.77,−0.76],\; b_2^+=0.35,\; W_1^+=\begin{bmatrix}1.82\\−0.76\end{bmatrix},\; b_1^+=\begin{bmatrix}0.18\\−0.08\end{bmatrix}.$

---

### Iteration 3 → 4

**Forward pass (start of Iteration 3). Loss:** $L=1.63$.

| x | y | z1 | h | $\hat{y}$ | e |
|:--:|:--:|:--|:--|:--:|:--:|
| -2 | 0.00 | [-3.46, 1.44] | [0.00, 1.44] | -0.74 | -0.74 |
| -1 | -1.00 | [-1.64, 0.68] | [0.00, 0.68] | -0.17 | 0.83 |
| 0 | 0.00 | [0.18, -0.08] | [0.18, 0.00] | 0.67 | 0.67 |
| 1 | 3.00 | [2.00, -0.84] | [2.00, 0.00] | 3.89 | 0.89 |
| 2 | 8.00 | [3.82, -1.60] | [3.82, 0.00] | 7.11 | -0.89 |

**Per-sample gradients:**

- *x=−2:* $e=−0.74$, $h=[0.00,1.44]$ → $\partial W_2|_s=[0.00,−1.07],\; \partial b_2|_s=−0.74$  
  $eW_2=−0.74[1.77,−0.76]=[−1.31,0.56]$ → $\delta(h)=[0.00,0.56]$  
  $\partial W_1|_s=[0.00,−1.12],\; \partial b_1|_s=[0.00,0.56]$

- *x=−1:* $e=0.83$, $h=[0.00,0.68]$ → $\partial W_2|_s=[0.00,0.56],\; \partial b_2|_s=0.83$  
  $eW_2=0.83[1.77,−0.76]=[1.47,−0.63]$ → $\delta(h)=[0.00,−0.63]$  
  $\partial W_1|_s=[0.00,0.63],\; \partial b_1|_s=[0.00,−0.63]$

- *x=0:* $e=0.67$, $h=[0.18,0.00]$ → $\partial W_2|_s=[0.12,0.00],\; \partial b_2|_s=0.67$  
  $eW_2=0.67[1.77,−0.76]=[1.19,−0.51]$ → $\delta(h)=[1.19,0.00]$  
  $\partial W_1|_s=[0.00,0.00],\; \partial b_1|_s=[1.19,0.00]$

- *x=1:* $e=0.89$, $h=[2.00,0.00]$ → $\partial W_2|_s=[1.78,0.00],\; \partial b_2|_s=0.89$  
  $eW_2=0.89[1.77,−0.76]=[1.58,−0.68]$ → $\delta(h)=[1.58,0.00]$  
  $\partial W_1|_s=[1.58,0.00],\; \partial b_1|_s=[1.58,0.00]$

- *x=2:* $e=−0.89$, $h=[3.82,0.00]$ → $\partial W_2|_s=[−3.40,0.00],\; \partial b_2|_s=−0.89$  
  $eW_2=−0.89[1.77,−0.76]=[−1.58,0.68]$ → $\delta(h)=[−1.58,0.00]$  
  $\partial W_1|_s=[−3.16,0.00],\; \partial b_1|_s=[−1.58,0.00]$

**Batch sums:** $\partial W_2=[−1.50,−0.51],\; \partial b_2=0.76,\; \partial W_1=[−1.58,−0.49],\; \partial b_1=[1.19,−0.07]$

**Update ($\alpha=0.05$):**  
$W_2^+=[1.84,−0.73],\; b_2^+=0.31,\; W_1^+=\begin{bmatrix}1.90\\−0.74\end{bmatrix},\; b_1^+=\begin{bmatrix}0.12\\−0.08\end{bmatrix}.$

---

### Iteration 4 → 5

**Forward pass (start of Iteration 4). Loss:** $L=1.38$.

| x | y | z1 | h | $\hat{y}$ | e |
|:--:|:--:|:--|:--|:--:|:--:|
| -2 | 0.00 | [-3.68, 1.40] | [0.00, 1.40] | -0.71 | -0.71 |
| -1 | -1.00 | [-1.78, 0.66] | [0.00, 0.66] | -0.17 | 0.83 |
| 0 | 0.00 | [0.12, -0.08] | [0.12, 0.00] | 0.53 | 0.53 |
| 1 | 3.00 | [2.02, -0.82] | [2.02, 0.00] | 4.03 | 1.03 |
| 2 | 8.00 | [3.92, -1.56] | [3.92, 0.00] | 7.52 | -0.48 |

**Per-sample gradients:**

- *x=−2:* $e=−0.71$, $h=[0.00,1.40]$ → $\partial W_2|_s=[0.00,−0.99],\; \partial b_2|_s=−0.71$  
  $eW_2=−0.71[1.84,−0.73]=[−1.31,0.52]$ → $\delta(h)=[0.00,0.52]$  
  $\partial W_1|_s=[0.00,−1.04],\; \partial b_1|_s=[0.00,0.52]$

- *x=−1:* $e=0.83$, $h=[0.00,0.66]$ → $\partial W_2|_s=[0.00,0.55],\; \partial b_2|_s=0.83$  
  $eW_2=0.83[1.84,−0.73]=[1.53,−0.61]$ → $\delta(h)=[0.00,−0.61]$  
  $\partial W_1|_s=[0.00,0.61],\; \partial b_1|_s=[0.00,−0.61]$

- *x=0:* $e=0.53$, $h=[0.12,0.00]$ → $\partial W_2|_s=[0.06,0.00],\; \partial b_2|_s=0.53$  
  $eW_2=0.53[1.84,−0.73]=[0.98,−0.39]$ → $\delta(h)=[0.98,0.00]$  
  $\partial W_1|_s=[0.00,0.00],\; \partial b_1|_s=[0.98,0.00]$

- *x=1:* $e=1.03$, $h=[2.02,0.00]$ → $\partial W_2|_s=[2.08,0.00],\; \partial b_2|_s=1.03$  
  $eW_2=1.03[1.84,−0.73]=[1.90,−0.75]$ → $\delta(h)=[1.90,0.00]$  
  $\partial W_1|_s=[1.90,0.00],\; \partial b_1|_s=[1.90,0.00]$

- *x=2:* $e=−0.48$, $h=[3.92,0.00]$ → $\partial W_2|_s=[−1.88,0.00],\; \partial b_2|_s=−0.48$  
  $eW_2=−0.48[1.84,−0.73]=[−0.88,0.35]$ → $\delta(h)=[−0.88,0.00]$  
  $\partial W_1|_s=[−1.76,0.00],\; \partial b_1|_s=[−0.88,0.00]$

**Batch sums:** $\partial W_2=[0.26,−0.44],\; \partial b_2=1.20,\; \partial W_1=[0.14,−0.43],\; \partial b_1=[2.00,−0.09]$

**Update ($\alpha=0.05$)** (applied to start-of-iteration-4 parameters $W_2=[1.84,−0.73],\, b_2=0.31,\, W_1=\begin{bmatrix}1.90\\-0.74\end{bmatrix},\, b_1=\begin{bmatrix}0.12\\-0.08\end{bmatrix}$):  
$W_2^+ = [1.84,−0.73] − 0.05[0.26,−0.44] = [1.83,−0.71]$  
$b_2^+ = 0.31 − 0.05(1.20) = 0.25$  
$W_1^+ = \begin{bmatrix}1.90\\-0.74\end{bmatrix} − 0.05\begin{bmatrix}0.14\\-0.43\end{bmatrix} = \begin{bmatrix}1.90\\-0.72\end{bmatrix}$  
$b_1^+ = \begin{bmatrix}0.12\\-0.08\end{bmatrix} − 0.05\begin{bmatrix}2.00\\-0.09\end{bmatrix} = \begin{bmatrix}0.02\\-0.07\end{bmatrix}$

---	

## Simple Neural Networks: Theory Walkthrough

---

### Stage 1: A Single Linear Layer

We begin with the simplest possible neural network:  
a single **linear function** of the form:

$$ y = Wx + b $$

- **W**: weights (slope parameters)  
- **b**: bias (intercept term)  
- **x**: input  
- **y**: output  

---

#### Stage 1 (continued)

The forward pass is straightforward:

```python
y = x @ W + b
```

During training, we compute gradients with respect to **W** and **b**.  
These are updated by gradient descent to minimize a loss function.

---

### Reflective Question

**What if we added a second layer?**  

- How many sets of **W** and **b** would we now have?  
- How would the forward computation change?  
- How would the backward pass (gradients) change?  

---

### Stage 2: Encapsulation into Objects

Instead of keeping track of separate **W** and **b**,  
we wrap them into a **Layer class**:

```python
class Layer:
    def __init__(self, in_dim, out_dim):
        self.W = ...
        self.b = ...
```

- Each instantiation of `Layer` has its own parameters.  
- This allows us to build multiple layers, each with its own weights and biases.
- The `Layer` class will hvave `forward` and `backward` functions.

---

### Stage 3: Sequential Composition

We can now compose multiple layers:

```python
model = [
    Layer(2, 4),
    Layer(4, 1)
]
```

- Forward pass: apply each layer in sequence.  
- Backward pass: propagate gradients in reverse order.  

---

#### Forward and Backward in Stage 3

- **Forward pass**:  
  Each layer takes the output of the previous layer as its input.  
  We can loop through all layers in order:  

```python
  # Forward pass
  input_data = x
  for layer in model:           # e.g., [Layer1, Layer2, OutputLayer]
      output_data = layer.forward(input_data) # including the nonlinear activation function
      input_data = output_data   # pass result to next layer

  y_hat = output_data            # final network output
```

- **Backward pass:**
  Each layer receives a gradient from the next layer, computes its local gradient, and passes the gradient further back.
  This requires looping in reverse order:
  
```python
# Backward pass
grad_output = dL_dyhat         # gradient of loss wrt final output
for layer in reversed(model): # process layers in reverse
    grad_input = layer.backward(grad_output)
    grad_output = grad_input   # pass gradient to previous layer
```

- **Key idea:**
  In forward prop, information flows forward: inputs → hidden layers → output.
  In backprop, error signals flow backward: output gradient → hidden layers → input.
  This mirrors the chain rule: each gradient depends on the derivative of the current layer and the gradient coming from the layer after it.

- **Forward loop** = *nested substitution* → function composition  
- **Backward loop** = *nested multiplication* → chain rule of derivatives

---

#### Forward Pass = Function Composition

At step k:

$$
a^{(k)} = f^{(k)}(a^{(k-1)}) \quad \Rightarrow \quad 
a^{(k)} = f^{(k)}( f^{(k-1)}( \cdots f^{(1)}(x) \cdots ) )
$$

```python
# k-th iteration (forward)
output_data = layer.forward(input_data)  
# a^(k) = f^(k)(a^(k-1))
input_data = output_data
```

Each iteration substitutes the previous output → building the composition.

**Two-layer example:**

$$
a^{(1)} = f^{(1)}(x), \quad
a^{(2)} = f^{(2)}(a^{(1)}) = f^{(2)}(f^{(1)}(x))
$$

Final output:  
$$
\hat{y} = a^{(2)} = (f^{(2)} \circ f^{(1)})(x)
$$

---

#### Backward Pass = Chain Rule

At step k:

$$
\frac{\partial L}{\partial a^{(k-1)}} 
= \Big(J f^{(k)}(a^{(k-1)})\Big)^\top 
\frac{\partial L}{\partial a^{(k)}}
$$

```python
# k-th reverse iteration (backward)
grad_input = layer.backward(grad_output)
# ∂L/∂a^(k-1) = (J f^(k)(a^(k-1)))^T ⋅ ∂L/∂a^(k)
grad_output = grad_input
```

Each iteration applies the chain rule → passing gradients backward.

**Two-layer example:**

1. Final layer:
$$
\delta^{(2)} = \frac{\partial L}{\partial a^{(2)}} \odot \phi'^{(2)}(z^{(2)})
$$

2. Previous layer:
$$
\delta^{(1)} = (W^{(2)})^\top \delta^{(2)} \odot \phi'^{(1)}(z^{(1)})
$$

3. Gradients:
$$
\frac{\partial L}{\partial W^{(2)}} = \delta^{(2)} (a^{(1)})^\top, \quad
\frac{\partial L}{\partial W^{(1)}} = \delta^{(1)} x^\top
$$

---

### Stage 4: Loss Functions

To train our network, we add a **loss function**:

- **Mean Squared Error (MSE)** for regression.  
- **Cross-Entropy Loss** for classification.  

The loss computes the difference between predictions and labels,  
and its gradient initiates the backward pass.

---

### Stage 5: Training Loop

The full training process:

1. Forward pass through all layers.  
2. Compute loss.  
3. Backward pass through all layers.  
4. Update each layer’s parameters with gradient descent.  

---

### Reflective Question

- How does encapsulation into objects make it easier to build deeper networks?  
- What patterns from this example are mirrored in large frameworks like **PyTorch** or **TensorFlow**?  

---

## Two-Hidden-Layer Neural Networks: Forward Pass & Backpropagation

---

### Overview & Placement in the Module

These slides extend the single-layer backpropagation you already developed to **two hidden layers**.  
We will (i) define the **forward propagation** with clear shapes and activations, and (ii) **derive backpropagation** using the chain rule, step by step and in both **component** and **matrix** forms.  
We also include intuition about why backprop runs in reverse and what each gradient represents.

---

### Forward Propagation: Notation & Shapes (Single Example)

- Input: $x\in\mathbb{R}^{d}$  
- Hidden layer widths: $h_1, h_2$  
- Output dimension: $m$  
- Parameters:  
  - $W^{(1)}\in\mathbb{R}^{h_1\times d},\quad b^{(1)}\in\mathbb{R}^{h_1}$  
  - $W^{(2)}\in\mathbb{R}^{h_2\times h_1},\quad b^{(2)}\in\mathbb{R}^{h_2}$  
  - $W^{(3)}\in\mathbb{R}^{m\times h_2},\quad b^{(3)}\in\mathbb{R}^{m}$  
- Activations (elementwise): $\phi_1,\ \phi_2$ (e.g., ReLU, tanh, sigmoid)  
- Output nonlinearity $g$ (identity or softmax, depending on task)

**Forward equations**
$$
\begin{aligned}
z^{(1)} &= W^{(1)}x + b^{(1)}, & a^{(1)} &= \phi_1\!\big(z^{(1)}\big), \\
z^{(2)} &= W^{(2)}a^{(1)} + b^{(2)}, & a^{(2)} &= \phi_2\!\big(z^{(2)}\big), \\
z^{(3)} &= W^{(3)}a^{(2)} + b^{(3)}, & \hat y = a^{(3)} &= g\!\big(z^{(3)}\big).
\end{aligned}
$$

**Loss (per example)**: $\ \mathcal{L}=\mathcal{L}(\hat y,y)$ is scalar.

---

### Forward Propagation: What Is Happening Conceptually?

1. **Layer 1 linear pre-activation**: compute a weighted sum of inputs + bias  
   $\displaystyle z^{(1)}=W^{(1)}x+b^{(1)}$.
2. **Layer 1 activation**: introduce nonlinearity  
   $\displaystyle a^{(1)}=\phi_1(z^{(1)})$ (e.g., ReLU turns negative values to $0$).
3. **Layer 2 linear pre-activation**: re-combine features from layer 1  
   $\displaystyle z^{(2)}=W^{(2)}a^{(1)}+b^{(2)}$.
4. **Layer 2 activation**: another nonlinearity  
   $\displaystyle a^{(2)}=\phi_2(z^{(2)})$.
5. **Output linear pre-activation**: map to output space  
   $\displaystyle z^{(3)}=W^{(3)}a^{(2)}+b^{(3)}$.
6. **Output nonlinearity**: task-specific transformation  
   - Regression: $g=\mathrm{id}\Rightarrow \hat y=z^{(3)}$  
   - Classification: $g=\mathrm{softmax}\Rightarrow \hat y=\mathrm{softmax}(z^{(3)})$.

---

### ReLU (Common Choice) and Its Derivative

- $\mathrm{ReLU}(z)=\max(0,z)$ (applied elementwise).  
- Derivative (for backprop):
$$
\mathrm{ReLU}'(z)=\begin{cases}
1, & z>0,\\
0, & z<0,\\
\text{(subgradient in }[0,1]\text{) at } z=0.
\end{cases}
$$
- With ReLU, the forward pass is **piecewise linear** and the derivative is an **indicator** of whether a unit is “active.”

---

### Backpropagation: High-Level Intuition

- **Goal**: compute $\nabla_{W^{(\ell)}}, \nabla_{b^{(\ell)}}$ for all layers.  
- **Why reverse order?** The loss $\mathcal{L}$ depends on lower layers **only through** higher layers.  
  By the **chain rule**, the gradient at layer $\ell$ is the product of the **upstream gradient** (from layer $\ell\!+\!1$) and the **local derivative** at $\ell$.  
- Backprop is simply **reusing intermediate chain-rule factors** so we do not repeatedly recompute Jacobians.

---

### Backpropagation: Define Error Signals (Single Example)

Let the **pre-activation gradients** (“deltas”) be
$$
\delta^{(3)} \stackrel{\mathrm{def}}{=} \frac{\partial \mathcal{L}}{\partial z^{(3)}},\qquad
\delta^{(2)} \stackrel{\mathrm{def}}{=} \frac{\partial \mathcal{L}}{\partial z^{(2)}},\qquad
\delta^{(1)} \stackrel{\mathrm{def}}{=} \frac{\partial \mathcal{L}}{\partial z^{(1)}}.
$$

We also use elementwise derivatives $\phi_1'(z^{(1)}), \phi_2'(z^{(2)})$, and $g'(z^{(3)})$.

---

### Output Layer Gradients

**Error signal**
$$
\delta^{(3)} = \nabla_{z^{(3)}}\mathcal{L} = \big(\nabla_{a^{(3)}}\mathcal{L}\big)\odot g'\!\big(z^{(3)}\big).
$$

**Parameter gradients**
$$
\boxed{\ \frac{\partial \mathcal{L}}{\partial W^{(3)}}=\delta^{(3)}(a^{(2)})^\top,\qquad
\frac{\partial \mathcal{L}}{\partial b^{(3)}}=\delta^{(3)}\ }.
$$

**Common simplifications**
- Regression (identity + MSE): $\delta^{(3)}=\hat y - y$.
- Multiclass (softmax + cross-entropy): $\delta^{(3)}=\hat y - y$.

---

### Backprop to Hidden Layer 2 (Between Output and Hidden 1)

**Propagate error to $z^{(2)}$**
$$
\delta^{(2)} = (W^{(3)})^\top \delta^{(3)} \;\odot\; \phi_2'\!\big(z^{(2)}\big).
$$

**Parameter gradients**
$$
\boxed{\ \frac{\partial \mathcal{L}}{\partial W^{(2)}}=\delta^{(2)}(a^{(1)})^\top,\qquad
\frac{\partial \mathcal{L}}{\partial b^{(2)}}=\delta^{(2)}\ }.
$$

**What is happening?**  
The upstream signal $\delta^{(3)}$ tells us **how sensitive the loss is to the output pre-activations**. Multiplying by $(W^{(3)})^\top$ routes this sensitivity back to each hidden-2 unit, and $\phi_2'$ scales by whether that unit was active and how steep its nonlinearity is there.

---

### Backprop to Hidden Layer 1 (Closest to Input)

**Propagate error to $z^{(1)}$**
$$
\delta^{(1)} = (W^{(2)})^\top \delta^{(2)} \;\odot\; \phi_1'\!\big(z^{(1)}\big).
$$

**Parameter gradients**
$$
\boxed{\ \frac{\partial \mathcal{L}}{\partial W^{(1)}}=\delta^{(1)}x^\top,\qquad
\frac{\partial \mathcal{L}}{\partial b^{(1)}}=\delta^{(1)}\ }.
$$

**What is happening?**  
We continue distributing sensitivity backward: which input features (via $x$) and which first-layer units contributed to the eventual error, as filtered through the second layer and its activation.

---

### Component-Wise Chain Rule (One Unit at a Time)

Index outputs by $k$, hidden-2 by $j$, hidden-1 by $i$, and input by $r$.

$$
\begin{aligned}
z^{(3)}_k &= \sum_{j} W^{(3)}_{kj} a^{(2)}_j + b^{(3)}_k,\quad & a^{(2)}_j &= \phi_2(z^{(2)}_j),\\
z^{(2)}_j &= \sum_{i} W^{(2)}_{ji} a^{(1)}_i + b^{(2)}_j,\quad & a^{(1)}_i &= \phi_1(z^{(1)}_i),\\
z^{(1)}_i &= \sum_{r} W^{(1)}_{ir} x_r + b^{(1)}_i. &&
\end{aligned}
$$

Then
$$
\frac{\partial \mathcal{L}}{\partial W^{(3)}_{kj}}=\delta^{(3)}_k\,a^{(2)}_j,\quad
\frac{\partial \mathcal{L}}{\partial b^{(3)}_k}=\delta^{(3)}_k,\quad
\delta^{(2)}_j=\Big(\sum_k \delta^{(3)}_k W^{(3)}_{kj}\Big)\phi_2'(z^{(2)}_j),
$$
$$
\frac{\partial \mathcal{L}}{\partial W^{(2)}_{ji}}=\delta^{(2)}_j\,a^{(1)}_i,\quad
\frac{\partial \mathcal{L}}{\partial b^{(2)}_j}=\delta^{(2)}_j,\quad
\delta^{(1)}_i=\Big(\sum_j \delta^{(2)}_j W^{(2)}_{ji}\Big)\phi_1'(z^{(1)}_i),
$$
$$
\frac{\partial \mathcal{L}}{\partial W^{(1)}_{ir}}=\delta^{(1)}_i\,x_r,\quad
\frac{\partial \mathcal{L}}{\partial b^{(1)}_i}=\delta^{(1)}_i.
$$

This is **exactly the chain rule** applied systematically.

---

### Mini-Batch Vectorization

For a batch of $B$ examples, stack columnwise:
- $X\in\mathbb{R}^{d\times B}$, $A^{(1)}\in\mathbb{R}^{h_1\times B}$, $A^{(2)}\in\mathbb{R}^{h_2\times B}$, $Z^{(\ell)}$ likewise.
- $\Delta^{(\ell)}$ stacks the $\delta^{(\ell)}$ columns.

**Backward (broadcast elementwise)**
$$
\begin{aligned}
\Delta^{(3)} &= \nabla_{A^{(3)}}\mathcal{L}\ \odot\ G'(Z^{(3)}),\\
\Delta^{(2)} &= (W^{(3)})^\top \Delta^{(3)}\ \odot\ \Phi_2'(Z^{(2)}),\\
\Delta^{(1)} &= (W^{(2)})^\top \Delta^{(2)}\ \odot\ \Phi_1'(Z^{(1)}).
\end{aligned}
$$

**Parameter gradients (sum/mean over batch)**
$$
\begin{aligned}
\frac{\partial \mathcal{L}}{\partial W^{(3)}} &= \Delta^{(3)}(A^{(2)})^\top,\quad &
\frac{\partial \mathcal{L}}{\partial b^{(3)}} &= \Delta^{(3)}\mathbf{1}_B,\\
\frac{\partial \mathcal{L}}{\partial W^{(2)}} &= \Delta^{(2)}(A^{(1)})^\top,\quad &
\frac{\partial \mathcal{L}}{\partial b^{(2)}} &= \Delta^{(2)}\mathbf{1}_B,\\
\frac{\partial \mathcal{L}}{\partial W^{(1)}} &= \Delta^{(1)}X^\top,\quad &
\frac{\partial \mathcal{L}}{\partial b^{(1)}} &= \Delta^{(1)}\mathbf{1}_B,
\end{aligned}
$$
where $\mathbf{1}_B$ is a length-$B$ all-ones vector. (Divide by $B$ if your loss averages over the batch.)

---

### Why This Matches the Chain Rule (Conceptual Slide)

- Each layer computes $z^{(\ell)}=W^{(\ell)}a^{(\ell-1)}+b^{(\ell)}$ and $a^{(\ell)}=\phi_\ell(z^{(\ell)})$.  
- The derivative $\frac{\partial \mathcal{L}}{\partial z^{(\ell)}}$ equals the upstream sensitivity from the next layer times the **local derivative**:  
  $\displaystyle \delta^{(\ell)} = \big((W^{(\ell+1)})^\top \delta^{(\ell+1)}\big)\odot \phi_\ell'(z^{(\ell)})$.  
- Parameter gradients are **outer products** of “error” $\delta^{(\ell)}$ with the **inputs to that layer** $a^{(\ell-1)}$:  
  $\displaystyle \frac{\partial \mathcal{L}}{\partial W^{(\ell)}}=\delta^{(\ell)}(a^{(\ell-1)})^\top$.  
- Backprop thus **accumulates** how a small change at a lower layer would ripple to the loss via all paths through higher layers.

---

### Two Common Output-Layer Choices

- **Regression (MSE, identity)**: $\ \hat y=z^{(3)},\ \ \delta^{(3)}=\hat y-y.$
- **Multiclass (softmax + cross-entropy)**: $\ \hat y=\mathrm{softmax}(z^{(3)}),\ \ \delta^{(3)}=\hat y-y.$

These remove the need to form the full softmax Jacobian explicitly.

---

### Sanity Checks & Debugging Tips

- **Numerical gradient check** (finite differences) on small models.  
- Watch **activation sparsity** with ReLU; “dead” units imply zero gradients.  
- Monitor **gradient norms** across layers to detect vanishing/exploding issues.  
- Use appropriate **initialization** (He/Glorot) and **learning rates**.

---

### Summary (Single Example)

$$
\begin{aligned}
z^{(1)} &= W^{(1)}x + b^{(1)}, & a^{(1)} &= \phi_1(z^{(1)}),\\
z^{(2)} &= W^{(2)}a^{(1)} + b^{(2)}, & a^{(2)} &= \phi_2(z^{(2)}),\\
z^{(3)} &= W^{(3)}a^{(2)} + b^{(3)}, & \hat y &= g(z^{(3)}),
\end{aligned}
$$

$$
\begin{aligned}
\delta^{(3)} &= \nabla_{a^{(3)}}\mathcal{L}\ \odot\ g'(z^{(3)})\quad (\text{often } \hat y-y),\\
\delta^{(2)} &= (W^{(3)})^\top \delta^{(3)} \ \odot\ \phi_2'(z^{(2)}),\\
\delta^{(1)} &= (W^{(2)})^\top \delta^{(2)} \ \odot\ \phi_1'(z^{(1)}),
\end{aligned}
$$

$$
\frac{\partial \mathcal{L}}{\partial W^{(3)}}=\delta^{(3)}(a^{(2)})^\top,\quad
\frac{\partial \mathcal{L}}{\partial b^{(3)}}=\delta^{(3)},\quad
\frac{\partial \mathcal{L}}{\partial W^{(2)}}=\delta^{(2)}(a^{(1)})^\top,\quad
\frac{\partial \mathcal{L}}{\partial b^{(2)}}=\delta^{(2)},\quad
\frac{\partial \mathcal{L}}{\partial W^{(1)}}=\delta^{(1)}x^\top,\quad
\frac{\partial \mathcal{L}}{\partial b^{(1)}}=\delta^{(1)}.
$$

This is backpropagation for **two hidden layers**, derived directly from the **chain rule**.

---

### Jacobian View

Let $\mathrm{Diag}(v)$ be a diagonal matrix with vector $v$ on the diagonal. Then
$$
\nabla_{z^{(2)}}\mathcal{L}=\Big(\frac{\partial z^{(3)}}{\partial a^{(2)}}\Big)^\top 
\Big(\frac{\partial a^{(2)}}{\partial z^{(2)}}\Big)^\top \nabla_{z^{(3)}}\mathcal{L}
= (W^{(3)})^\top \mathrm{Diag}\!\big(\phi_2'(z^{(2)})\big)\,\delta^{(3)},
$$
and similarly for layer 1. Parameter gradients follow since
$\ \partial z^{(\ell)}/\partial W^{(\ell)} = I \otimes (a^{(\ell-1)})^\top$,
which reduces to the outer products shown above.

---

## Open Colab: Linear Function Estimator (Single-Layer)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/LinearFunctionEstimatorNN.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linearfunctionestimatornn-6): [cell 6](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linearfunctionestimatornn-6) [cell 7](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linearfunctionestimatornn-7) <!-- code-viz link -->

---

## Notebook Overview: Linear Function Estimator (Multi-Layer)

**What the code does**

- Extends to a small MLP: $ \hat{y} = W_2\,\sigma(W_1 x + b_1) + b_2 $.
- Still fits (possibly) linear or piecewise-linear mappings depending on $\sigma$.
- Compares optimizers (SGD vs. Adam) and capacity (hidden width).

**Math performed**

- Forward pass as above; MSE loss.  
- Backprop (vectorized):

  $$
  \delta^{(2)} = \hat{y}-y,\quad
  \frac{\partial \mathcal{L}}{\partial W^{(2)}}=\delta^{(2)}h^\top,\quad
  \delta^{(1)}=(W^{(2)})^\top\delta^{(2)}\odot \sigma'(z^{(1)}),\quad
  \frac{\partial \mathcal{L}}{\partial W^{(1)}}=\delta^{(1)}x^\top
  $$

**Key takeaways**

- With nonlinearity, depth increases expressivity even on simple data.
- Proper initialization (He/Glorot) and learning-rate choice are critical.

---

## Open Colab: Linear Function Estimator (Multi-Layer)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/LinearFunctionEstimatorMultiLayerNN.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linearfunctionestimatormultilayernn-6): [cell 6](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linearfunctionestimatormultilayernn-6) [cell 7](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linearfunctionestimatormultilayernn-7) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linearfunctionestimatormultilayernn-8) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-linearfunctionestimatormultilayernn-9) <!-- code-viz link -->

---

## Notebook Overview: Nonlinear Function Estimator (MLP)

**What the code does**

- Samples from a nonlinear target (e.g., $y=\sin(2\pi x)+\epsilon$).
- Trains an MLP with hidden width $m$ and activation $\sigma$ to approximate it.
- Compares bias/variance by sweeping $m$ and plotting validation error.

**Math performed**

- Forward: $ h=\sigma(W^{(1)}x+b^{(1)}),\ \hat{y}=W^{(2)}h+b^{(2)} $.  
- Regularization: weight decay adds $\lambda\lVert W\rVert_2^2$ to the loss.  
- Early stopping monitors validation loss $ \mathcal{L}_{val} $.

**Key takeaways**

- Under/overfitting emerges as a function of capacity and regularization.
- Visualization of residuals clarifies where model misses the target.

---

## Open Colab: Nonlinear Function Estimator (MLP)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/NonLinearFunctionEstimatorMultiLayerNN.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-nonlinearfunctionestimatormultilayernn-6): [cell 6](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-nonlinearfunctionestimatormultilayernn-6) [cell 7](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-nonlinearfunctionestimatormultilayernn-7) [cell 8](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-nonlinearfunctionestimatormultilayernn-8) [cell 9](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-nonlinearfunctionestimatormultilayernn-9) [cell 10](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-nonlinearfunctionestimatormultilayernn-10) <!-- code-viz link -->

---

## Notebook Overview: MNIST NN from Scratch

**What the code does**

- Implements a 2-layer NN *without* deep-learning libraries (NumPy only).  
- Builds forward and manual backprop; verifies gradients with finite differences.  
- Trains on MNIST; reports accuracy and confusion matrix.

**Math performed**

- Cross-entropy with softmax:
  $$
  p=\mathrm{softmax}(z),\quad \mathcal{L} = -\sum_{c} y_c\log p_c
  $$
- Gradient for logits $z$: $\frac{\partial \mathcal{L}}{\partial z}=p-y$.  
- Backprop through layers as in vectorized derivation.

**Key takeaways**

- Ground-up implementation cements understanding of gradient flow.  
- Numerical gradient checks are powerful debugging tools.

---

## Open Colab: MNIST NN from Scratch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/Simple_MNIST_NN_from_scratch.ipynb)

[Visualize this notebook's examples](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-simple-mnist-nn-from-scratch-1): [cell 1](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-nb-simple-mnist-nn-from-scratch-1) <!-- code-viz link -->

---

## Notebook Overview: Credit Score Feature Weight Estimator

**What the code does**

- Trains a logistic/linear model to estimate feature weights for credit scoring.  
- Evaluates performance and fairness across subgroups (e.g., parity metrics).  
- Visualizes coefficients and calibration/reliability.

**Math performed**

- Logistic regression: $ p(y=1\mid x)=\sigma(w^\top x + b) $, BCE loss.  
- Calibration: compares predicted $p$ to empirical frequency; ECE bins probabilities.  
- Fairness metrics: disparate impact $=\frac{\Pr[\hat{y}=1\,|\,A=1]}{\Pr[\hat{y}=1\,|\,A=0]}$, etc.

**Key takeaways**

- Feature weights offer interpretability; beware confounding and leakage.  
- Fairness evaluation is multi-metric; no single score suffices.

---

## Open Colab: Credit Score Feature Weight Estimator

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/CreditScoreFeatureWeightEstimator.ipynb)

---

## Open Colab: Neural Networks: Zero to Hero (Andrej Karpathy)

These are Karpathy's own lecture notebooks from [nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero) (MIT licensed), vendored in this repository at `files/nn-zero-to-hero` and opened here directly from the upstream repository so you always get the canonical version. Work through them in order alongside the videos above.

**Lecture 1  -  micrograd (first half): derivatives and the expression graph**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/karpathy/nn-zero-to-hero/blob/master/lectures/micrograd/micrograd_lecture_first_half_roughly.ipynb)

**Lecture 1  -  micrograd (second half): a neural net on top of the autograd engine**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/karpathy/nn-zero-to-hero/blob/master/lectures/micrograd/micrograd_lecture_second_half_roughly.ipynb)

**Lecture 3  -  a multilayer perceptron, embeddings, and minibatch training**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part2_mlp.ipynb)

**Lecture 4  -  activations, gradients, initialization, and BatchNorm**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part3_bn.ipynb)

**Lecture 5  -  manual backpropagation through the whole network**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/karpathy/nn-zero-to-hero/blob/master/lectures/makemore/makemore_part4_backprop.ipynb)

There is also a [companion exercise notebook for Lecture 5](https://colab.research.google.com/drive/1WV2oi2fh9XXyldh02wupFQX0wh5ZC-z-?usp=sharing) with the gradients blanked out for you to fill in  -  excellent preparation for the *Implementing a Neural Network* assignment.

## Convolutional Neural Networks (CNNs)

---

### Open Colab: CNN Tutorial

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/CNN_Tutorial.ipynb)

[![Neural Networks Part 8: Image Classification with Convolutional Neural Networks (StatQuest)](https://img.youtube.com/vi/HGwBXDKFk9I/0.jpg)](https://www.youtube.com/watch?v=HGwBXDKFk9I)

*Video summary (text equivalent):* StatQuest builds a tiny CNN by hand  -  sliding a filter over an image to make a feature map, pooling to shrink it, and feeding the result to a small dense network  -  showing why convolution gives translation tolerance and drastically fewer parameters than a fully connected layer.

---

### 1. Motivation & Intuition

Traditional **fully connected neural networks** treat each input feature as independent.  
For image data, this is inefficient because spatial locality (the proximity of pixels) is ignored  -  every pixel connects to every neuron, leading to a huge number of parameters.

**Convolutional Neural Networks (CNNs)** exploit two key ideas:

1. **Local Connectivity:**  
   Neighboring pixels are more strongly correlated than distant ones.  
   CNNs connect each neuron to only a small region of the input, called a **receptive field**.

2. **Weight Sharing:**  
   The same set of weights (a **filter** or **kernel**) is used across all locations in the image.  
   This dramatically reduces the number of parameters and allows the network to detect the same pattern anywhere in the image.

---

### 2. Convolution Operation (Mathematical Foundation)

A **convolution** between an image $I$ and a kernel $K$ is defined as:

$$
S(i, j) = (I * K)(i, j) = \sum_m \sum_n I(i - m, j - n) K(m, n)
$$

In deep learning frameworks, we usually implement **cross-correlation** (without flipping the kernel):

$$
S(i, j) = \sum_m \sum_n I(i + m, j + n) K(m, n)
$$

Each kernel learns to detect a **feature** (e.g., an edge, corner, texture).

---

### 3. Layers in a CNN

1. **Convolutional Layer:**  
   Applies filters that produce *feature maps*.

2. **Activation (ReLU):**  
   Introduces nonlinearity:  
   $$ \text{ReLU}(x) = \max(0, x) $$

3. **Pooling Layer:**  
   Reduces spatial size (downsampling).  
   Commonly: **Max Pooling**  -  keeps the maximum value in each small region.

4. **Fully Connected Layer:**  
   After flattening, acts as a classifier using learned features.

5. **Softmax Output Layer:**  
   Produces a probability distribution over classes:
   $$
   P(y = k | \mathbf{x}) = \frac{e^{z_k}}{\sum_j e^{z_j}}
   $$

---

### 4. CNN Architecture Overview

For a grayscale image of size $(H, W)$:

| Layer | Input | Operation | Output Shape |
|--------|--------|------------|----------------|
| Conv2D | $(H, W, 1)$ | 5×5 kernel, stride 1 | $(H-4, W-4, N_1)$ |
| ReLU |  -  | elementwise | same |
| MaxPool | 2×2 | downsample | $(\frac{H-4}{2}, \frac{W-4}{2}, N_1)$ |
| Conv2D |  -  | 3×3 kernel | smaller |
| Flatten |  -  | vectorize | $(N,)$ |
| Dense |  -  | fully connected | $(K)$ |

---

### 5. Gradient of Convolution (Backprop Intuition)

Each filter weight is updated by convolving the **input** with the **gradient of the loss** w.r.t. the output feature map.

If $L$ is the loss, and $\frac{\partial L}{\partial S}$ is the gradient at the output of the convolution:

$$
\frac{\partial L}{\partial K} = I * \frac{\partial L}{\partial S}
$$

The weight update follows:

$$
K \leftarrow K - \eta \frac{\partial L}{\partial K}
$$

where $\eta$ is the learning rate.

---

### 6. Code Example: CNN for MNIST Digits

```python
import tensorflow as tf
from tensorflow.keras import layers, models, datasets

# Load and normalize MNIST
(x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()
x_train = x_train[..., tf.newaxis] / 255.0
x_test = x_test[..., tf.newaxis] / 255.0

# Define CNN architecture
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

# Compile and train
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.fit(x_train, y_train, epochs=3, validation_split=0.1)

test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Test accuracy: {test_acc:.3f}")
```

---

### 7. Visualizing Filters and Feature Maps

Each convolutional filter learns distinct spatial features.

```python
# Extract first layer weights
filters, biases = model.layers[0].get_weights()
print(filters.shape)  # (3, 3, 1, 32)

# Visualize some filters
import matplotlib.pyplot as plt
for i in range(6):
    plt.subplot(1,6,i+1)
    plt.imshow(filters[:,:,0,i], cmap='gray')
    plt.axis('off')
plt.show()
```

---

### 8. CNN Summary

| Concept | Intuition | Effect |
|----------|------------|---------|
| Convolution | Detects spatial features | Reduces parameters |
| ReLU | Adds nonlinearity | Enables complex functions |
| Pooling | Summarizes local regions | Provides invariance |
| Weight sharing | Same filter across image | Translation invariance |
| Stacking layers | Composes features | Detects high-level patterns |

CNNs are particularly effective in vision, audio, and spatiotemporal tasks where local structure matters.

---

### Exercises

1. Replace ReLU with LeakyReLU or ELU and compare accuracy.  
2. Add Dropout between dense layers and observe overfitting behavior.  
3. Visualize intermediate feature maps for a given test image.  
4. Experiment with different kernel sizes (3×3, 5×5).  

---

## Recurrent Neural Networks (RNNs)

---

### Open Colab: RNN Tutorial

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/RNN_Tutorial.ipynb)

[![Recurrent Neural Networks (RNNs), Clearly Explained!!! (StatQuest)](https://img.youtube.com/vi/AsNTP8Kwu80/0.jpg)](https://www.youtube.com/watch?v=AsNTP8Kwu80)

*Video summary (text equivalent):* StatQuest shows how a recurrent connection lets one network handle inputs of any length (stock histories, sentences) by reusing the same weights at every time step  -  and demonstrates, with concrete numbers, how repeatedly multiplying by that shared weight makes gradients vanish or explode.

---

### 1. Motivation & Intuition

While CNNs excel at spatial data (images), many tasks involve **sequences**  -  e.g., text, speech, time series  -  where **temporal order** and **context** matter.

Traditional feed-forward networks assume all inputs are independent, making them unable to capture sequential dependencies.

**Recurrent Neural Networks (RNNs)** address this by introducing a *hidden state* that carries information from previous time steps forward through the network.

---

### 2. Sequential Processing: The Recurrent Idea

At time step $t$:

- Input: $x_t$
- Hidden state: $h_t$
- Output: $y_t$

The recurrence relations are:

$$
h_t = f(W_{hx} x_t + W_{hh} h_{t-1} + b_h)
$$
$$
y_t = g(W_{yh} h_t + b_y)
$$

Here, $f$ is often $\tanh$ or ReLU, and $g$ could be a softmax (for classification).

This structure creates a **computational graph with cycles**, allowing information to persist across time.

---

### 3. RNN Unrolled Through Time

Over a sequence of $T$ steps, the RNN can be “unrolled” into a feed-forward network with *shared weights*:

$$
h_1 = f(W_{hx}x_1 + W_{hh}h_0)
$$
$$
h_2 = f(W_{hx}x_2 + W_{hh}h_1)
$$
$$
\vdots
$$
$$
h_T = f(W_{hx}x_T + W_{hh}h_{T-1})
$$

Each $h_t$ depends on all previous inputs $x_1, \dots, x_t$, capturing temporal dependencies.

---

### 4. Training via Backpropagation Through Time (BPTT)

RNNs are trained using **Backpropagation Through Time (BPTT)**  -  an extension of backpropagation that unrolls the recurrent connections over all time steps.

The gradient of the loss $L$ with respect to parameters (e.g., $W_{hh}$) depends on **repeated products of derivatives**:

$$
\frac{\partial L}{\partial W_{hh}} \propto \prod_{t=1}^T \frac{\partial h_t}{\partial h_{t-1}}
$$

This product can **explode** (become huge) or **vanish** (approach zero), making long-range dependencies difficult to learn.

---

### 5. Addressing Vanishing/Exploding Gradients

1. **Gradient Clipping:**  
   Rescales gradients if their norm exceeds a threshold.

2. **Gated Architectures:**  
   LSTMs and GRUs introduce *gates* that control how information flows, allowing memory to persist longer.

---

### 6. LSTM (Long Short-Term Memory)

[![Long Short-Term Memory (LSTM), Clearly Explained (StatQuest)](https://img.youtube.com/vi/YCzL96nL7j0/0.jpg)](https://www.youtube.com/watch?v=YCzL96nL7j0)

*Video summary (text equivalent):* StatQuest walks through the LSTM cell gate by gate  -  forget, input, and output  -  showing how separate long-term (cell state) and short-term (hidden state) memory paths let gradients flow across many time steps, solving the vanishing-gradient problem of plain RNNs.

LSTMs introduce a **cell state** $c_t$ and **gates** to regulate information:

$$
\begin{align}
f_t &= \sigma(W_f [h_{t-1}, x_t] + b_f) &\text{(forget gate)}\\
i_t &= \sigma(W_i [h_{t-1}, x_t] + b_i) &\text{(input gate)}\\
\tilde{c}_t &= \tanh(W_c [h_{t-1}, x_t] + b_c) &\text{(candidate)}\\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t &\text{(new cell state)}\\
o_t &= \sigma(W_o [h_{t-1}, x_t] + b_o) &\text{(output gate)}\\
h_t &= o_t \odot \tanh(c_t) &\text{(new hidden state)}
\end{align}
$$

These gates allow selective memory and control information flow across long sequences.

---

### 7. Code Example: Character-Level Text Generation

```python
import tensorflow as tf
from tensorflow.keras import layers, models

# Example: Predict next character in text
text = "hello world"
chars = sorted(set(text))
char_to_idx = {c:i for i,c in enumerate(chars)}
idx_to_char = {i:c for c,i in char_to_idx.items()}

# Prepare sequences
seq_length = 4
X = []
y = []
for i in range(len(text) - seq_length):
    seq = text[i:i+seq_length]
    X.append([char_to_idx[c] for c in seq])
    y.append(char_to_idx[text[i+seq_length]])

X = tf.keras.utils.to_categorical(X, num_classes=len(chars))
y = tf.keras.utils.to_categorical(y, num_classes=len(chars))

# Define RNN model
model = models.Sequential([
    layers.SimpleRNN(64, input_shape=(seq_length, len(chars))),
    layers.Dense(len(chars), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy')
model.fit(X, y, epochs=200, verbose=0)

# Generate text
input_seq = "hell"
for _ in range(10):
    x = tf.keras.utils.to_categorical([[char_to_idx[c] for c in input_seq[-4:]]],
                                      num_classes=len(chars))
    pred = model.predict(x, verbose=0)
    next_char = idx_to_char[tf.argmax(pred[0]).numpy()]
    input_seq += next_char

print("Generated text:", input_seq)
```

---

### 8. Visualizing Sequence Flow

Conceptually, RNNs process sequences **one element at a time**, updating the hidden state:

$$
h_t = f(x_t, h_{t-1})
$$

The hidden state acts as the “memory” that summarizes all previous inputs.

---

### 9. When to Use RNNs, LSTMs, and GRUs

| Model | Pros | Cons | Use Case |
|--------|------|------|-----------|
| RNN | Simple, interpretable | Vanishing gradients | Short sequences |
| LSTM | Handles long dependencies | More parameters | Long-term dependencies (e.g., language) |
| GRU | Fewer gates, faster | Slightly less expressive | Real-time tasks, streaming data |

---

### 10. Summary

- RNNs maintain **hidden states** to capture sequential context.  
- Training via **BPTT** can cause gradient instability.  
- **LSTMs/GRUs** introduce gating to mitigate these issues.  
- These architectures underpin many NLP systems: translation, speech recognition, and text generation.

---

### Exercises

1. Modify the example to use an **LSTM** layer instead of `SimpleRNN`.  
2. Visualize hidden state activations over time.  
3. Try using a **GRU** for faster convergence.  
4. Feed longer sequences from a real dataset (e.g., text8, IMDB).  

---

## References & Further Reading

- Goodfellow, Bengio, Courville. *Deep Learning*. MIT Press.  
- Bishop. *Pattern Recognition and Machine Learning*.  
- Cybenko (1989), Hornik (1991): Universal approximation.  
- Zhang et al. (2017): Understanding Deep Learning Requires Re-thinking generalization.  
- Dosovitskiy et al. (2021): An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale
