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

This deck is part 1 of 3: tensors, the full backpropagation derivation, and the calculus of error. Continue with [Part 2: chain rule review and training by hand](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-neuralnets-practice-2.md) and [Part 3: two-hidden-layer networks, notebooks, and CNNs](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-neuralnets-practice-3.md).

## Tensors

[![Tensors for Neural Networks, Clearly Explained!!! (StatQuest)](https://img.youtube.com/vi/L35fFDpwIM4/0.jpg)](https://www.youtube.com/watch?v=L35fFDpwIM4)

*Video summary (text equivalent):* StatQuest explains that a "tensor" in deep learning is just an $n$-dimensional array (scalar, vector, matrix, and up), plus the GPU storage and automatic differentiation that frameworks attach to it. It is bookkeeping, not exotic mathematics.

## Build It Yourself: *Neural Networks: Zero to Hero*

The videos below are from Andrej Karpathy's [*Neural Networks: Zero to Hero*](https://github.com/karpathy/nn-zero-to-hero) series (MIT licensed), vendored into this repository at `files/nn-zero-to-hero`. Where the sections above *derive* backpropagation, these *build* it  -  every line typed out, no framework magic. Lecture 1 is the single best companion to this module; watch it alongside the Backprop Equations collected below and the XOR estimator assignment.

[![The spelled-out intro to neural networks and backpropagation: building micrograd (Andrej Karpathy)](https://img.youtube.com/vi/VMj-3S1tku0/0.jpg)](https://www.youtube.com/watch?v=VMj-3S1tku0)

*Video summary (text equivalent):* Karpathy builds a scalar-valued automatic-differentiation engine from nothing. A `Value` object remembers which operation produced it and which values fed into it, so the expression graph records itself as you compute; each node then knows its own local derivative, and the chain rule is applied backward through the graph in topological order. Having built that machinery, he wires the same `Value` objects into a small multilayer perceptron and trains it  -  demonstrating that "backpropagation" is precisely the bookkeeping our $\delta^{(\ell)}$ recursion describes, and that PyTorch's `.backward()` is this same idea at scale.

[![Building makemore Part 2: MLP (Andrej Karpathy)](https://img.youtube.com/vi/TCH_1BHY58I/0.jpg)](https://youtu.be/TCH_1BHY58I)

*Video summary (text equivalent):* Implements the Bengio et al. (2003) character-level MLP: an embedding lookup table, a hidden `tanh` layer, and a softmax output trained on cross-entropy. Along the way it covers the practical machinery this module's assignments need  -  minibatching, finding a workable learning rate by sweeping it, and splitting data into train/dev/test to tell overfitting from underfitting.

[![Building makemore Part 3: Activations & Gradients, BatchNorm (Andrej Karpathy)](https://img.youtube.com/vi/P6sfmUTpUmc/0.jpg)](https://youtu.be/P6sfmUTpUmc)

*Video summary (text equivalent):* Shows *why* a badly initialized network fails to train: oversized initial weights saturate `tanh`, the local derivative $\phi'(z)$ goes to zero, and gradients die on the way back. Karpathy diagnoses this by plotting histograms of activations and gradients layer by layer, fixes it with Kaiming-style initialization scaling, and then introduces batch normalization as a way to keep each layer's pre-activations well-conditioned during training.

[![Building makemore Part 4: Becoming a Backprop Ninja (Andrej Karpathy)](https://img.youtube.com/vi/q8SA3rM6ckI/0.jpg)](https://youtu.be/q8SA3rM6ckI)

*Video summary (text equivalent):* Deletes `loss.backward()` and backpropagates the entire two-layer MLP by hand  -  through cross-entropy, batch normalization, the matrix multiplies, `tanh`, and the embedding lookup  -  checking each hand-derived gradient against the framework's. This is the same exercise as the shape-matching derivations below, done end-to-end on a real network, and it is the fastest way to make the $(B, k)$ bookkeeping stop feeling arbitrary.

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

*This section uses the single-example half-squared error $L_i=\tfrac12(y_i-\hat y_i)^2$ for the hand derivation; the class convention is the plain mean squared error, so its gradients carry a factor of 2.*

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
`lin.dW += lam*lin.W`, matching the \(\tfrac{\lambda}{2}\|W\|^2\) penalty above (or use `2*lam*lin.W` only if you defined the penalty without the half), and discuss scaling conventions (with/without $\tfrac{1}{2}$).

---
