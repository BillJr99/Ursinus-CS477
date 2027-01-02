<!--
author:   William M. Mongan
language: en
narrator: US English Male

comment: Render with https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-neuralnets.md

import: https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md

link:   https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-4
        https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap

-->

# Foundations of AI: Neural Networks

William M. Mongan  
Department of Mathematics, Computer Science, and Statistics

A neural network is a function with adjustable parts. Today we see why it needs a bend in the middle, and how the chain rule tells every adjustable part which way to move.

**By the end of today you can:**

- Explain what a neuron computes and why a network needs a nonlinear activation
- Show that stacked affine layers collapse into one
- Train a small network on XOR and read its decision boundary
- Derive the gradients for a one-hidden-layer network, one chain-rule step at a time
- Match each line of backpropagation code to its formula, and check it with finite differences

**Roles:** Manager, Recorder, Presenter, Reflector. The Recorder keeps one running list of the formulas your team derives.

**Today's plan:**

1. What a neuron computes, and why a network needs a nonlinear activation.
2. Stacked affine maps collapse into one.
3. XOR by hand, then in code, and read the decision boundary.
4. Backpropagation for one hidden layer, one chain-rule step at a time.
5. The same gradients in code, checked with finite differences.

Worked examples with real output: [the neural networks tutorial](https://www.billmongan.com/Ursinus-CS477/Tutorials/NeuralNetworks).

<details><summary>Speaker notes</summary>

The practice deck has the extra derivations and CNN and RNN notes.

</details>

## What Is a Neural Network?

A **neural network** is a function $f_\theta: \mathbb{R}^d \to \mathbb{R}^k$ built from affine maps and nonlinearities. The smallest useful one is

$$
\hat{y} = f_\theta(x) = W_2\,\sigma(W_1 x + b_1) + b_2
$$

where $\sigma$ is an activation function applied to each element. The parameters $\theta=(W,b)$ are learned by gradient descent on a loss.

[![Gradient descent, how neural networks learn, by 3blue1brown](https://img.youtube.com/vi/IHZwWFHWa-w/0.jpg)](https://www.youtube.com/watch?v=IHZwWFHWa-w)

*Video summary (text equivalent):* 3Blue1Brown draws the loss as a surface and shows gradient descent taking repeated small steps downhill, which is the picture behind the parameter updates used throughout this module.

**Discuss:** In $W_2\,\sigma(W_1 x + b_1) + b_2$, which symbols are data and which are parameters?

**Do:** Count the parameters when $d=2$, the hidden layer has 2 units, and $k=1$.

<details><summary>Speaker notes</summary>

Have teams count the weights and biases.

</details>

## Stacked Affine Maps Collapse

An **affine** map is a linear map plus a constant shift: $z = Wx + b$. Stack two and you get one:

$$
z_2 = W_2 (W_1 x + b_1) + b_2 = (W_2 W_1) x + (W_2 b_1 + b_2)
$$

By induction, any number of affine layers is still one affine map:

$$
W_k (\cdots (W_2(W_1 x + b_1)+b_2)\cdots ) + b_k = \tilde{W}x+\tilde{b}
$$

So without a nonlinearity, a "deep" network is a linear model, however many layers it has. That is not all bad: affine maps are well understood, and we can reuse linear algebra on them.

**Discuss:** Name a function a linear model cannot fit. (Try $y=x^2$, $\sin x$, or XOR.)

**Do:** Take $W_1=2$, $b_1=1$, $W_2=3$, $b_2=-4$. What single $\tilde{W}$ and $\tilde{b}$ do the two layers equal?

<details><summary>Speaker notes</summary>

Have teams write the composition by hand, then write XOR on the board.

</details>

## Why We Need Nonlinearity

An **activation function** bends the space between layers, so a network can draw curved boundaries.

- **ReLU:** $\max(0,z)$. Fast and sparse, but a unit can "die" if $z<0$ always.
- **tanh:** values in $(-1,1)$, zero-centered and smooth, but flat at the ends, so gradients shrink.
- **Sigmoid:** $\sigma(z)=\frac{1}{1+e^{-z}}$. Reads as a probability, but flat at the ends and not zero-centered.
- **Leaky ReLU, GELU:** variants that keep gradients alive for $z<0$.

<a title="Ringdongdang, CC BY-SA 4.0 &lt;https://creativecommons.org/licenses/by-sa/4.0&gt;, via Wikimedia Commons" href="https://commons.wikimedia.org/wiki/File:ReLU_and_GELU.svg"><img width="256" alt="A depiction of the Rectified Linear Unit and the Gaussian Error Linear Unit" src="https://commons.wikimedia.org/w/index.php?title=Special:Redirect/file/ReLU_and_GELU.svg"></a>

<a title="Fylwind at English Wikipedia, Public domain, via Wikimedia Commons" href="https://commons.wikimedia.org/wiki/File:Sinh_cosh_tanh.svg"><img width="256" alt="Sinh cosh tanh" src="https://commons.wikimedia.org/w/index.php?title=Special:Redirect/file/Sinh_cosh_tanh.svg"></a>

<a title="Qef, Public domain, via Wikimedia Commons" href="https://commons.wikimedia.org/wiki/File:Logistic-curve.svg"><img width="512" alt="Sigmoid Function Plot / Logistic Curve" src="https://commons.wikimedia.org/w/index.php?title=Special:Redirect/file/Logistic-curve.svg"></a>

**Universal approximation (the idea):** with a non-polynomial activation, one hidden layer can approximate any continuous function on a bounded region as closely as you like. It does not say how many units, or how to find the weights.

**Discuss:** Which of these activations is flat for large positive $z$? What does that do to the gradient?

**Do:** Sketch XOR's four points. Convince your team that no single line separates the classes.

<details><summary>Speaker notes</summary>

The theorem promises a good network exists, not that training will find it.

</details>

## Where the Activation Goes

The activation comes right after the affine map, on the **pre-activation** $z$.

1. Compute $z = Wx + b$.
2. Apply the activation to each element: $a = \operatorname{ReLU}(z) = \max(0, z)$.
3. Pass $a$ to the next layer.

For a one-hidden-layer network:

$$
h = \operatorname{ReLU}(W^{(1)}x + b^{(1)}), \qquad \hat{y} = W^{(2)} h + b^{(2)}
$$

The output layer often uses a different activation: the identity for regression, softmax for classification. Without a nonlinearity somewhere between the affine maps, the network collapses again.

**Do:** For $z=(-2, 0.5, 3)$, write $a=\operatorname{ReLU}(z)$.

<details><summary>Speaker notes</summary>

The rhythm is affine, activation, affine, activation.

</details>

## Example: XOR with One Hidden Layer

Let's code a network with one hidden layer of two sigmoid units:

<img src="https://www.billmongan.com/Ursinus-CS477/files/activities/neuralnets-xor-points.png" alt="The four XOR input points plotted in the plane, marked as class 0 and class 1." /> />

Run it to see the linear inseparability and the network that fixes it.

<!-- run: id=cs477-liascript-neuralnets-1 viz=plain -->
```python
# XOR neural network demo (manual 2-layer NN + decision boundary plot)

import numpy as np
import matplotlib.pyplot as plt

# ------------------------
# 1. Data
# ------------------------
X = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
y = np.array([[0],[1],[1],[0]])  # column vector

# ------------------------
# 2. Plot raw XOR points
# ------------------------
plt.figure()
plt.title("XOR in input space (not linearly separable)")
plt.scatter(X[y.flatten()==0,0], X[y.flatten()==0,1], label="class 0", marker="o")
plt.scatter(X[y.flatten()==1,0], X[y.flatten()==1,1], label="class 1", marker="x")
plt.legend()
plt.xlabel("x1")
plt.ylabel("x2")

# ------------------------
# 3. Define NN (2-2-1 architecture)
# ------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_deriv(z):
    s = sigmoid(z)
    return s * (1 - s)

rng = np.random.default_rng(0)
W1 = rng.normal(0, 1, (2, 2))   # 2 inputs -> 2 hidden
b1 = np.zeros((1, 2))
W2 = rng.normal(0, 1, (2, 1))   # 2 hidden -> 1 output
b2 = np.zeros((1, 1))

# ------------------------
# 4. Train with gradient descent
# ------------------------
lr = 0.5
epochs = 10000

for epoch in range(epochs):
    # forward
    z1 = X @ W1 + b1
    a1 = sigmoid(z1)
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)

    # loss (MSE)
    loss = np.mean((a2 - y)**2)

    # backward
    dloss_da2 = 2 * (a2 - y) / y.shape[0]
    dloss_dz2 = dloss_da2 * sigmoid_deriv(z2)

    dloss_dW2 = a1.T @ dloss_dz2
    dloss_db2 = np.sum(dloss_dz2, axis=0, keepdims=True)

    dloss_da1 = dloss_dz2 @ W2.T
    dloss_dz1 = dloss_da1 * sigmoid_deriv(z1)

    dloss_dW1 = X.T @ dloss_dz1
    dloss_db1 = np.sum(dloss_dz1, axis=0, keepdims=True)

    # update
    W2 -= lr * dloss_dW2
    b2 -= lr * dloss_db2
    W1 -= lr * dloss_dW1
    b1 -= lr * dloss_db1

    if epoch % 2000 == 0:
        print(f"Epoch {epoch}, loss={loss:.4f}")

print("\nFinal predictions on training data:")
print(a2.round(3))

# ------------------------
# 5. Plot decision boundary (classification map)
# ------------------------
xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 200),
                     np.linspace(-0.5, 1.5, 200))
grid = np.c_[xx.ravel(), yy.ravel()]

# forward pass on grid
z1g = grid @ W1 + b1
a1g = sigmoid(z1g)
z2g = a1g @ W2 + b2
a2g = sigmoid(z2g)
Z = a2g.reshape(xx.shape)

# plot filled contour
plt.contourf(xx, yy, Z, levels=[0,0.5,1], alpha=0.3, colors=["lightblue","lightcoral"])
plt.colorbar(label="Predicted probability (class 1)")

# re-plot training points on top
plt.scatter(X[y.flatten()==0,0], X[y.flatten()==0,1], label="class 0", marker="o", edgecolor="k")
plt.scatter(X[y.flatten()==1,0], X[y.flatten()==1,1], label="class 1", marker="x", c="k")
plt.legend()
plt.title("XOR with learned decision boundary")
plt.show()

# ------------------------
# 6. Test some values
# ------------------------
def predict(Xtest):
    z1t = Xtest @ W1 + b1
    a1t = sigmoid(z1t)
    z2t = a1t @ W2 + b2
    a2t = sigmoid(z2t)
    return a2t

test_inputs = np.array([
    [0,0],
    [0,1],
    [1,0],
    [1,1],
    [0.2,0.8],
    [0.9,0.9]
])

print("\nTesting some inputs:")
for x in test_inputs:
    pred = predict(x.reshape(1,-1))
    print(f"Input {x} -> Predicted {pred[0,0]:.3f}")
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-neuralnets-1) <!-- code-viz link -->

The two classes are separable in $(h_1, h_2)$ space even though they were not in $(x_1, x_2)$. That is "affine, then nonlinearity" at work.

**Discuss:** Before you run it, predict what the final predictions for the four inputs will be.

**Do:** Run it, then change `lr` to `0.01` and run again. What happens to the loss, and why?

<details><summary>Speaker notes</summary>

Have teams explain the second run in terms of step size.

</details>

## Reading the Decision Boundary

The boundary starts nearly flat and bends to separate the classes as epochs pass.

<img src="https://www.billmongan.com/Ursinus-CS477/files/activities/neuralnets-gif1.gif" alt="Animation of the learned decision boundary over the training epochs." /> alt="Decision boundary over training" width="520">

**Discuss:** Where in the snapshots does the network first get all four points right?

**Do:** Find the epoch where the boundary stops moving much. What does that say about the loss?

<details><summary>Speaker notes</summary>

Have students say what the gradient must be doing when the boundary stops moving.

</details>

## Reading the Weights

The heatmap shows $W_1$ and $W_2$; the $W_1$ weights come in pairs, one per input feature.

<img src="https://www.billmongan.com/Ursinus-CS477/files/activities/neuralnets-gif2.gif" alt="Heatmaps of the first- and second-layer weights as training proceeds." /> alt="Weights heatmap over training" width="720">

The per-sample views show each input's prediction early in training and late in training.

<img src="https://www.billmongan.com/Ursinus-CS477/files/activities/neuralnets-gif3.gif" alt="Per-sample predictions early in training, one panel per XOR input." /> alt="Epoch 1 per-sample contributions" width="520">

<img src="https://www.billmongan.com/Ursinus-CS477/files/activities/neuralnets-gif4.gif" alt="Per-sample predictions late in training, one panel per XOR input." /> alt="Epoch 120 per-sample contributions" width="520">

**Discuss:** Which hidden unit has a large weight on both inputs? What might it be detecting?

**Do:** Compare the first and last per-sample frames. Which points moved most?

<details><summary>Speaker notes</summary>

Have teams say what each hidden unit responds to.

</details>

## One Neuron, One Chain Rule

Start small: one input, one hidden unit, one output.

- Net input: $z = wx + b$
- Hidden activation: $h = f(z)$
- Output: $\hat{y} = vh + c$
- Loss: $L = \tfrac{1}{2}(y - \hat{y})^2$

Work backward from the loss. Each line multiplies by one local derivative:

$$
\frac{\partial L}{\partial \hat{y}} = \hat{y}-y,\quad
\frac{\partial L}{\partial v} = (\hat{y}-y)h,\quad
\frac{\partial L}{\partial c} = \hat{y}-y
$$

$$
\frac{\partial L}{\partial h} = (\hat{y}-y)v,\quad
\frac{\partial L}{\partial z} = (\hat{y}-y)v\,f'(z)
$$

$$
\boxed{\frac{\partial L}{\partial w} = (\hat{y}-y)v\,f'(z)\,x},\qquad
\boxed{\frac{\partial L}{\partial b} = (\hat{y}-y)v\,f'(z)}
$$

**Why the $\tfrac{1}{2}$?** The 2 from the square cancels it, so $\partial L/\partial \hat{y}$ is just $\hat{y}-y$.

**Discuss:** Which factor in $\partial L/\partial w$ comes from the loss, which from the output weight, and which from the activation?

**Do:** Cover the boxed lines and rebuild $\partial L/\partial w$ from the line above it.

<details><summary>Speaker notes</summary>

Have teams rebuild the derivative instead of copying it.

</details>

## Check It with Numbers

Take $x=2$, $y=5$, $w=1$, $b=0$, $v=1$, $c=0$, $f=\tanh$. Forward: $z=2$, $h=\tanh 2$, $\hat{y}=h$. The finite-difference check compares the formula to a measured slope:

$$
\frac{\partial L}{\partial \theta}\approx \frac{L(\theta+\epsilon)-L(\theta-\epsilon)}{2\epsilon}
$$

<!-- run: id=cs477-liascript-neuralnets-2 viz=env -->
```python
# Tiny numeric check for the scalar case
import numpy as np

x, y = 2.0, 5.0
w, b = 1.0, 0.0
v, c = 1.0, 0.0

def forward(w, b, v, c):
    z1 = w * x + b
    h  = np.tanh(z1)
    yhat = v * h + c
    L = 0.5 * (yhat - y)**2
    return L, z1, h, yhat

# analytic gradient wrt w
L, z1, h, yhat = forward(w, b, v, c)
dL_dyhat = yhat - y
dL_dz1 = dL_dyhat * v * (1 - np.tanh(z1)**2)
dL_dw = dL_dz1 * x

# finite difference
eps = 1e-5
L_plus, *_ = forward(w + eps, b, v, c)
L_minus, *_ = forward(w - eps, b, v, c)
fd = (L_plus - L_minus) / (2 * eps)

print("Analytic dL/dw:", dL_dw)
print("Finite diff   :", fd)
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-neuralnets-2) <!-- code-viz link -->

**Discuss:** How many digits should the two numbers agree to? What would a mismatch tell you?

**Do:** Run it. Then break the formula on purpose (drop the `(1 - np.tanh(z1)**2)` factor) and run again.

<details><summary>Speaker notes</summary>

A finite-difference check never trusts your calculus.

</details>

## From One Neuron to a Layer: Setup

Now a batch of $N$ examples, with sigmoid at both layers.

| Symbol | Shape |
|---|---|
| Inputs $X$ | $N \times d$ |
| Targets $Y$ | $N \times o$ |
| $W_1,\ b_1$ | $d \times h,\ 1 \times h$ |
| $W_2,\ b_2$ | $h \times o,\ 1 \times o$ |

**Forward pass:**

$$
\begin{aligned}
Z_1 &= X W_1 + \mathbf{1} b_1 &&\in \mathbb{R}^{N \times h} \\
A_1 &= \sigma(Z_1) &&\in \mathbb{R}^{N \times h} \\
Z_2 &= A_1 W_2 + \mathbf{1} b_2 &&\in \mathbb{R}^{N \times o} \\
A_2 &= \sigma(Z_2) &&\in \mathbb{R}^{N \times o}
\end{aligned}
$$

$\sigma(t) = \frac{1}{1+e^{-t}}$ acts on each element. The loss is the mean squared error over the batch and outputs (the course convention: no $\tfrac{1}{2}$ factor):

$$
L = \frac{1}{No} \sum_{i=1}^N \sum_{k=1}^o \bigl(A_{2,ik} - Y_{ik}\bigr)^2
$$

**Discuss:** Why must the shape of every gradient match the shape of the thing it is the gradient of?

**Do:** Check that each product in the forward pass has matching inner dimensions.

<details><summary>Speaker notes</summary>

Shapes are the best debugging tool in this unit.

</details>

## Backward: The Loss and the Output Sigmoid

The square's derivative is $2(a-y)$, and we divide by $N$ and $o$:

$$
\frac{\partial L}{\partial A_2} = \frac{2}{No}(A_2 - Y)
$$

The parameters $W_2, b_2$ act through $Z_2$, and $A_2=\sigma(Z_2)$, so the chain rule gives

$$
\frac{\partial L}{\partial Z_2} = \frac{\partial L}{\partial A_2} \odot \sigma'(Z_2),
\qquad \sigma'(Z_2) = A_2(1-A_2)
$$

where $\odot$ means element-by-element multiplication. The gradient flows from the loss, through the activation's slope, to the pre-activation.

**Discuss:** The sigmoid slope $A_2(1-A_2)$ is largest at $A_2=0.5$. What happens to learning when the output saturates near 0 or 1?

**Do:** Write $\partial L/\partial Z_2$ for one example with $A_2=0.8$ and $Y=1$ (take $N=o=1$).

<details><summary>Speaker notes</summary>

Check they substitute into all three factors, and ask what the sign tells them.

</details>

## Backward: The Output Layer's Parameters

Each pre-activation is $Z_{2,ik} = \sum_{j} A_{1,ij} W_{2,jk} + b_{2,k}$: $W_{2,jk}$ scales $A_{1,ij}$, and $b_{2,k}$ adds to every row. Summing over the batch:

$$
\frac{\partial L}{\partial W_{2,jk}} = \sum_{i=1}^N \frac{\partial L}{\partial Z_{2,ik}} A_{1,ij},
\qquad
\frac{\partial L}{\partial b_{2,k}} = \sum_{i=1}^N \frac{\partial L}{\partial Z_{2,ik}}
$$

In matrix form:

$$
\frac{\partial L}{\partial W_2} = A_1^\top \frac{\partial L}{\partial Z_2},
\qquad
\frac{\partial L}{\partial b_2} = \text{sum of the rows of } \frac{\partial L}{\partial Z_2}
$$

The shapes check out: $A_1^\top$ is $h\times N$ and $\partial L/\partial Z_2$ is $N\times o$, so $\partial L/\partial W_2$ is $h \times o$, the shape of $W_2$.

**Discuss:** Why does the bias gradient sum over the batch while the weight gradient multiplies by $A_1^\top$?

**Do:** Work out the shape of $\partial L/\partial b_2$ and confirm it matches $b_2$.

<details><summary>Speaker notes</summary>

Check the bias gradient shape on paper.

</details>

## Backward: To the Hidden Layer

Each hidden activation $A_{1,ij}$ affects every output through $W_{2,jk}$, so its gradient sums over the outputs:

$$
\frac{\partial L}{\partial A_{1,ij}} = \sum_{k=1}^o \frac{\partial L}{\partial Z_{2,ik}} W_{2,jk}
\quad\Longrightarrow\quad
\frac{\partial L}{\partial A_1} = \frac{\partial L}{\partial Z_2} W_2^\top
$$

Then the hidden sigmoid works like the output sigmoid, element by element:

$$
\frac{\partial L}{\partial Z_1} = \frac{\partial L}{\partial A_1} \odot \sigma'(Z_1),
\qquad \sigma'(Z_1) = A_1(1-A_1)
$$

The shapes check again: $(N\times o)(o\times h)=N\times h$.

**Discuss:** Compare this slide with the one before it. Which matrix is transposed in each, and why?

**Do:** Write the shape of every term in $\partial L/\partial Z_1$.

<details><summary>Speaker notes</summary>

Have teams say when a transpose is used and when a slope is used.

</details>

## Backward: The First Layer's Parameters

The first layer has the same form as the output layer, with $X$ in place of $A_1$:

$$
\frac{\partial L}{\partial W_1} = X^\top \frac{\partial L}{\partial Z_1},
\qquad
\frac{\partial L}{\partial b_1} = \text{sum of the rows of } \frac{\partial L}{\partial Z_1}
$$

$W_1$ is $d\times h$ and $b_1$ is $1\times h$, which matches. That is all of backpropagation for this network: eight lines.

**Discuss:** If we added a third layer, which of these slides would repeat?

**Do:** Write the whole backward pass as a list of seven formulas, from $\partial L/\partial A_2$ to $\partial L/\partial b_1$.

<details><summary>Speaker notes</summary>

Check the list against the earlier slides.

</details>

## Code Beside the Math

Each line of the XOR code is one formula. The forward pass:

```python
z1 = X @ W1 + b1    # Z1 = X W1 + b1
a1 = sigmoid(z1)    # A1 = sigma(Z1)
z2 = a1 @ W2 + b2   # Z2 = A1 W2 + b2
a2 = sigmoid(z2)    # A2 = sigma(Z2)
loss = np.mean((a2 - y)**2)
```

The backward pass:

```python
dloss_da2 = 2 * (a2 - y) / y.shape[0]                  # dL/dA2
dloss_dz2 = dloss_da2 * sigmoid_deriv(z2)              # dL/dZ2 = dL/dA2 * sigma'(Z2)
dloss_dW2 = a1.T @ dloss_dz2                           # dL/dW2 = A1^T dL/dZ2
dloss_db2 = np.sum(dloss_dz2, axis=0, keepdims=True)   # dL/db2 = sum of rows
dloss_da1 = dloss_dz2 @ W2.T                           # dL/dA1 = dL/dZ2 W2^T
dloss_dz1 = dloss_da1 * sigmoid_deriv(z1)              # dL/dZ1 = dL/dA1 * sigma'(Z1)
dloss_dW1 = X.T @ dloss_dz1                            # dL/dW1 = X^T dL/dZ1
dloss_db1 = np.sum(dloss_dz1, axis=0, keepdims=True)   # dL/db1 = sum of rows
```

(`y.shape[0]` is $N$, and the XOR network has one output, so $o=1$.)

**Discuss:** Which line of code is the "multiply by a transpose" move, and which is the "multiply by a slope" move?

**Do:** Match each code line to its formula on the last four slides, and tick them off.

<details><summary>Speaker notes</summary>

In the lab they fill in `Linear.backward` and `MLP.backward`.

</details>

## Classification: Softmax and Cross-Entropy

For classification with $C$ classes, the output layer produces logits $z$, and $p=\mathrm{softmax}(z)$, with $p_c = e^{z_c}/\sum_j e^{z_j}$. With one-hot targets $Y$ and cross-entropy loss, the derivative simplifies to

$$
\mathcal{L}=\frac{1}{B}\sum_{i=1}^B \Big(-\sum_{c} Y_{ic}\log p_{ic}\Big)
\quad\Rightarrow\quad
\boxed{\; \frac{\partial \mathcal{L}}{\partial z} = p - Y \;}
$$

This has the same shape as regression's $\hat{Y}-Y$. The softmax Jacobian and the cross-entropy derivative cancel, so you code the fused form:

```python
# probs: (B, C), Y_onehot: (B, C)
def softmax_cross_entropy_backward(probs, Y_onehot):
    # returns dL/dlogits
    return (probs - Y_onehot) / probs.shape[0]
```

**Discuss:** Why is a fused softmax plus cross-entropy more numerically stable than coding them separately?

**Do:** For $p=(0.7, 0.2, 0.1)$ and the true class 1, write $\partial\mathcal{L}/\partial z$ before dividing by $B$.

<details><summary>Speaker notes</summary>

Look for sign errors when they compute the gradient.

</details>

## Debugging Checklist

1. **Shapes:** every matrix product and every gradient has the shape you expect.
2. **Tiny batch:** the loss falls when you train on two or three examples. If it cannot, something is broken.
3. **Finite differences:** on a small random network, analytic and numeric gradients agree to about $10^{-4}$ relative error.
4. **Caches:** store $Z_1$, $A_1$, and $Z_2$ on the forward pass so backward does not recompute them.
5. **Scaling:** decide whether your MSE has the $\tfrac{1}{2}$ and the batch average, then use the same choice everywhere.

**Discuss:** Your loss goes to `nan` on the first step. Which item do you check first?

**Do:** Pick one item and say what code you would write to test it in three to five lines.

<details><summary>Speaker notes</summary>

Finite differences catch what the other checks miss.

</details>

## Convergence: What to Expect

- The training loss usually falls over epochs. Validation loss falls and then levels off. If it climbs while training loss falls, you are overfitting.
- The **learning rate** sets the step size: too large diverges or oscillates, too small crawls.
- **Minibatches** add noise to each step, which can help escape shallow minima.
- In practice: initialize with He or Glorot scaling, normalize layers, decay the learning rate, add weight decay or dropout, track gradient norms, and set seeds so runs repeat.

**Discuss:** Training loss is 0.01 and validation loss is 0.40. What is happening, and what would you try?

**Do:** Open the XOR code and set `lr = 5`. Compare the loss at epoch 2000 with the `lr = 0.5` run.

<details><summary>Speaker notes</summary>

A learning rate that works here can diverge on a bigger network, so sweep it.

</details>

## Next Steps

- Do the **Linear** and **MLP** parts of the lab: the `backward` methods are the formulas on these slides.
- After class, work through the [practice deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-neuralnets-practice.md): the full back-substitution, the regularization gradients, by-hand training examples, the Colab notebooks, and the CNN and RNN notes. It is split into [Part 2: chain rule review and training by hand](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-neuralnets-practice-2.md) and [Part 3: two-hidden-layer networks, notebooks, CNNs and RNNs](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-neuralnets-practice-3.md).
- Watch Karpathy's micrograd lecture (linked in the practice deck) alongside the one-neuron slide.

**Discuss:** What is the one idea from today you could explain to a classmate who missed it?

**Do:** Write that idea in one sentence in your team notes.

<details><summary>Speaker notes</summary>

Backpropagation is the chain rule, applied backward one layer at a time, with a transpose for each matrix and a slope for each activation.

</details>

## Check: Nonlinearity and the Chain Rule

A linear model cannot fit which of these?

[( )] a straight-line trend
[(X)] XOR
[( )] a line with noise
[( )] a single threshold

Without a nonlinearity between affine layers, a deep network is:

[( )] a polynomial model
[(X)] still one affine map
[( )] a random function
[( )] an ensemble

For $L=\tfrac12(y-\hat y)^2$ and $\hat y = v h + c$, the derivative $\partial L/\partial v$ is:

[( )] $(y-\hat y)$
[(X)] $(y-\hat y)h$
[( )] $(\hat y-y)c$
[( )] $v(y-\hat y)$

<details><summary>Speaker notes</summary>

Have teams vote before revealing. The first two checks catch the "layers add power" misconception; the third is the first line of backprop.

</details>

## Reflection

- **Personal:** Where have you trusted a score or a prediction without knowing why?
- **Technical:** Which part of backpropagation still feels like a recipe rather than a reason?
- **Societal:** Who is affected when a network like this is used to rank or reject people?

## Further Reading

These are optional. Use them after class if you want more depth.

- [Karpathy, Zero to Hero, Lecture 1 Notebook (first half): micrograd](https://ipynb.js.org/?url=https%3A%2F%2Fraw.githubusercontent.com%2Fkarpathy%2Fnn-zero-to-hero%2Frefs%2Fheads%2Fmaster%2Flectures%2Fmicrograd%2Fmicrograd_lecture_first_half_roughly.ipynb)
- [Machine Learning Systems: DL Primer](https://web.archive.org/web/20250826223440/https://www.mlsysbook.ai/assets/downloads/Machine-Learning-Systems.pdf)
- [Karpathy, Zero to Hero, Lecture 1: The Spelled-Out Intro to Backpropagation, Building micrograd (Video)](https://www.youtube.com/watch?v=VMj-3S1tku0)
- [Karpathy, Zero to Hero, Lecture 1 Notebook (second half): Building a Neural Net on micrograd](https://ipynb.js.org/?url=https%3A%2F%2Fraw.githubusercontent.com%2Fkarpathy%2Fnn-zero-to-hero%2Frefs%2Fheads%2Fmaster%2Flectures%2Fmicrograd%2Fmicrograd_lecture_second_half_roughly.ipynb)
- [Karpathy, Zero to Hero, Lecture 3: Building makemore Part 2, Multilayer Perceptron (Video)](https://youtu.be/TCH_1BHY58I)
- [Karpathy, Zero to Hero, Lecture 3 Notebook: Multilayer Perceptron](https://ipynb.js.org/?url=https%3A%2F%2Fraw.githubusercontent.com%2Fkarpathy%2Fnn-zero-to-hero%2Frefs%2Fheads%2Fmaster%2Flectures%2Fmakemore%2Fmakemore_part2_mlp.ipynb)
