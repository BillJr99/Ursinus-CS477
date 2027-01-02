<!--
author:   William M. Mongan
language: en
narrator: US English Male

comment: Render with https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-neuralnets-practice-3.md

import: https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md

link:   https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-4
        https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap

-->

# Neural Networks: Practice and Going Further, Part 3

This is part 3 of 3. Go back to [Part 1: tensors and backpropagation](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-neuralnets-practice.md) or [Part 2: chain rule review and training by hand](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-neuralnets-practice-2.md). The in-class deck is [Foundations of AI: Neural Networks](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-neuralnets.md).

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

*This derivation uses the per-example half-squared error; under the class convention (plain MSE) the regression $\delta^{(3)}$ is $2(\hat y-y)$.*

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

A shorter class deck on these two architectures, with the in-class checks, is [CNNs and RNNs](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-cnnrnn.md). This page keeps the longer treatment.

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

---

## Reflection

- **Personal:** Did drawing the shapes help more than the algebra? When does a picture earn its place?
- **Technical:** Where in a two-hidden-layer network would a shape mismatch show up first?
- **Societal:** What changes when a vision model's errors can be predicted from its architecture?
