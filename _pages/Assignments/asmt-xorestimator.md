---
layout: assignment
permalink: Assignments/XOREstimator
title: "Assignment: XOR Formula Estimator (Step‑by‑Step Tutorial)"

info:
  points: 100
  goals:
    - Understand why XOR is not linearly separable and how a small neural net solves it.
    - Read weights/biases from an interactive model (TensorFlow Playground) to derive an explicit formula.
    - Fit a linear estimator to XOR, evaluate failure modes, and reason about feature engineering.
  purpose: "You will explore the limitations of applying linear estimators to non-linear functions, but instead of overcoming this by adding a nonlinear activation function to the neural net, you will add a nonlinear feature that enables one to classify the output linearly."    
  concepts:
    - "Neural networks work by applying linear perceptrons in series, with a nonlinear activation function."
    - "Nonlinear relationships cannot be modeled by linear perceptrons alone."
    - "One can create nonlinear features as inputs to a neural network that map linearly to the outputs for linear classifications.  This feature engineering enables one to have better control over the input features to a neural network, and to better understand the underlying model."
  tasks:  
    - "Run a neural network on the XOR truth table using TensorFlow playground to observe the model formula weights."
    - "Interpret the neural network weights as a closed-form equation relating the inputs to the outputs via the computed weights and biases."
    - "Attempt to train a linear classifier on the XOR dataset (which is not possible), and add a nonlinear activation function to improve classification."
    - "Create a higher-dimension feature and use that to classify the data using linear classifiers only."
  first_draft:
    description: "A short first draft, scored 1 to 3 in each category. Submit it by its due date and use the feedback in your final draft."
    rubric:
      - description: "Playground weights recorded"
        one: "No weights recorded."
        two: "Some hidden weights recorded, but not the output weights or biases."
        three: "All hidden and output weights and biases recorded from a trained network."
      - description: "Stage 2 formula and truth-table check"
        one: "No formula yet."
        two: "A formula is written, but fewer than four inputs are evaluated."
        three: "The formula and all four truth-table evaluations are shown."
      - description: "Questions for feedback"
        one: "No questions or notes."
        two: "A question or blocker is described, but not what you tried."
        three: "Specific questions about what is hard, with what you already tried."
      - description: "Submitted on time"
        one: "Submitted more than 2 days after the first-draft due date, or not at all."
        two: "Submitted 1 to 2 days after the first-draft due date."
        three: "Submitted by the first-draft due date."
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
        three: "The names the assignment specifies are followed (for example A1, A2, Z, w, b and v), and any other names are clear and use one convention throughout."
  rubric:
    - weight: 8
      description: "Stage 1: Playground weights and biases recorded"
      preemerging: "Your submission gives the recorded hidden-neuron weights and biases and the output weights and bias from the preset Playground network only in part, and it is missing a trained state (accuracy above 0.95 or a stable loss)."
      beginning: "Your submission gives the recorded hidden-neuron weights and biases and the output weights and bias from the preset Playground network, but it is unclear or incorrect on a trained state (accuracy above 0.95 or a stable loss)."
      progressing: "Your submission gives the recorded hidden-neuron weights and biases and the output weights and bias from the preset Playground network with a trained state (accuracy above 0.95 or a stable loss), with one small gap."
      proficient: "Your submission gives the recorded hidden-neuron weights and biases and the output weights and bias from the preset Playground network with a trained state (accuracy above 0.95 or a stable loss), and you say why you chose it."
    - weight: 8
      description: "Stage 1: numeric formula, decision regions and the two-hyperplane explanation"
      preemerging: "The explanation of how the hidden neurons combine to make XOR, with your numeric formula and a decision-region sketch: no answer, or an answer that does not address the question."
      beginning: "The explanation of how the hidden neurons combine to make XOR, with your numeric formula and a decision-region sketch: an answer in a sentence with no reason."
      progressing: "The explanation of how the hidden neurons combine to make XOR, with your numeric formula and a decision-region sketch: a correct answer with a reason from the course material or your results."
      proficient: "The explanation of how the hidden neurons combine to make XOR, with your numeric formula and a decision-region sketch: a correct answer with a reason and an example or number from your own work."
    - weight: 8
      description: "Stage 2: hidden activations for the four truth-table inputs"
      preemerging: "The four hidden-neuron evaluations: the setup and a first step are shown, but fewer than half of the steps."
      beginning: "The four hidden-neuron evaluations: most steps are shown, with one or two errors that carry through to the answer."
      progressing: "The four hidden-neuron evaluations: every step is shown and the final answer is correct, with one small slip in an intermediate value."
      proficient: "The four hidden-neuron evaluations: every step is shown and labeled, every intermediate value is correct, and the final answer is clearly marked."
    - weight: 7
      description: "Stage 2: output for all four inputs, threshold at 0.5, and the formula and table"
      preemerging: "The four output evaluations with the filled-in formula and the table of results: the setup and a first step are shown, but fewer than half of the steps."
      beginning: "The four output evaluations with the filled-in formula and the table of results: most steps are shown, with one or two errors that carry through to the answer."
      progressing: "The four output evaluations with the filled-in formula and the table of results: every step is shown and the final answer is correct, with one small slip in an intermediate value."
      proficient: "The four output evaluations with the filled-in formula and the table of results: every step is shown and labeled, every intermediate value is correct, and the final answer is clearly marked."
    - weight: 8
      description: "Stage 3: linear estimator fit to the XOR truth table and checkpoint answer"
      preemerging: "Your code for the linear model fit (w1, w2, b) on the truth table is incomplete or does not run."
      beginning: "Your code for the linear model fit (w1, w2, b) on the truth table runs but gives wrong results when checked against the reported error and the reason a linear model cannot reach zero error, or you hardcoded the answer."
      progressing: "Your code for the linear model fit (w1, w2, b) on the truth table runs and gives correct results when checked against the reported error and the reason a linear model cannot reach zero error, with one small defect or missing check."
      proficient: "Your code for the linear model fit (w1, w2, b) on the truth table runs and gives correct results when checked against the reported error and the reason a linear model cannot reach zero error, and your submission shows how you verified it."
    - weight: 6
      description: "Stage 3: revised model with two layers and a ReLU activation"
      preemerging: "Your code for the two layer ReLU revision is incomplete or does not run."
      beginning: "Your code for the two layer ReLU revision runs but gives wrong results when checked against the result you observe and a sentence on what happened, or you hardcoded the answer."
      progressing: "Your code for the two layer ReLU revision runs and gives correct results when checked against the result you observe and a sentence on what happened, with one small defect or missing check."
      proficient: "Your code for the two layer ReLU revision runs and gives correct results when checked against the result you observe and a sentence on what happened, and your submission shows how you verified it."
    - weight: 8
      description: "Stage 3.3: generalization accuracy and self-consistency accuracy"
      preemerging: "Your code for Both accuracies (random test points, and the Playground network on the truth table without labels) is incomplete or does not run."
      beginning: "Your code for Both accuracies (random test points, and the Playground network on the truth table without labels) runs but gives wrong results when checked against the reported numbers, or you hardcoded the answer."
      progressing: "Your code for Both accuracies (random test points, and the Playground network on the truth table without labels) runs and gives correct results when checked against the reported numbers, with one small defect or missing check."
      proficient: "Your code for Both accuracies (random test points, and the Playground network on the truth table without labels) runs and gives correct results when checked against the reported numbers, and your submission shows how you verified it."
    - weight: 5
      description: "Stage 3.3: why compute both accuracies, and which model to trust"
      preemerging: "The discussion of both accuracies and which model you trust: no answer, or an answer that does not address the question."
      beginning: "The discussion of both accuracies and which model you trust: an answer in a sentence with no reason."
      progressing: "The discussion of both accuracies and which model you trust: a correct answer with a reason from the course material or your results."
      proficient: "The discussion of both accuracies and which model you trust: a correct answer with a reason and an example or number from your own work."
    - weight: 6
      description: "Stage 4: interaction feature A1*A2 makes the linear model solve XOR"
      preemerging: "Your code for the augmented linear model with the A1*A2 feature and its formula b + w1*x1 + w2*x2 + w3*x3 is incomplete or does not run."
      beginning: "Your code for the augmented linear model with the A1*A2 feature and its formula b + w1*x1 + w2*x2 + w3*x3 runs but gives wrong results when checked against all four truth-table rows classified correctly, or you hardcoded the answer."
      progressing: "Your code for the augmented linear model with the A1*A2 feature and its formula b + w1*x1 + w2*x2 + w3*x3 runs and gives correct results when checked against all four truth-table rows classified correctly, with one small defect or missing check."
      proficient: "Your code for the augmented linear model with the A1*A2 feature and its formula b + w1*x1 + w2*x2 + w3*x3 runs and gives correct results when checked against all four truth-table rows classified correctly, and your submission shows how you verified it."
    - weight: 4
      description: "Stage 4: representation versus learning reflection"
      preemerging: "The reflection on engineered features versus learned features: no answer, or an answer that does not address the question."
      beginning: "The reflection on engineered features versus learned features: an answer in a sentence with no reason."
      progressing: "The reflection on engineered features versus learned features: a correct answer with a reason from the course material or your results."
      proficient: "The reflection on engineered features versus learned features: a correct answer with a reason and an example or number from your own work."
    - weight: 3
      description: "Submitted on time"
      preemerging: "Submitted 6 to 10 days after the due date."
      beginning: "Submitted 3 to 5 days after the due date."
      progressing: "Submitted 1 to 2 days after the due date."
      proficient: "Submitted by the due date. (The 10% per day late penalty and the 10 day closing date in the syllabus are applied separately.)"
    - weight: 3
      description: "Submission logistics"
      preemerging: "Submitted in the wrong place or format, or split across several submissions, so the grader has to ask for it."
      beginning: "Submitted in the right place, but with the wrong file type, more than one submission, or links that do not open."
      progressing: "Submitted once in the right place with the right file types, with one broken link or stray file."
      proficient: "One submission, in the course submission system (Canvas) as the page lists, correct file types, and every link opens."
    - weight: 4
      description: "Documentation"
      preemerging: "Almost no comments or notes, and a reader cannot tell how to run your work."
      beginning: "Some comments or notes, but a reader cannot tell what each stage does or how to run it."
      progressing: "Code has docstrings or comments on each function, markdown notes explain each stage, and seeds, hyperparameters and library versions are listed, with one gap."
      proficient: "Code has docstrings or comments on each function, markdown notes explain each stage, and seeds, hyperparameters and library versions are listed, and a reader can run it from the instructions alone."
    - weight: 3
      description: "All required files included"
      preemerging: "More than half of the items in What to Turn In are missing."
      beginning: "One or two required items are missing, empty, or will not open."
      progressing: "Every required item is present and opens, but one is incomplete."
      proficient: "Every item in What to Turn In is present, opens, and is complete: your notes with the Playground weights, the explicit formula and truth-table table, the code for Stages 3 and 4, and the short 1 to 2 page report."
    - weight: 3
      description: "Nothing extraneous"
      preemerging: "The submission includes build output, a virtual environment, large data files, a secret, or several old copies."
      beginning: "The submission includes several stray items (.DS_Store, __pycache__, .ipynb_checkpoints, duplicate or old versions)."
      progressing: "One or two stray files that do not affect the work."
      proficient: "Only the required items: no checkpoints, caches, virtual environments, data dumps, old copies or secrets."
    - weight: 3
      description: "Organization"
      preemerging: "The notebook or files are in no clear order, or cells fail when run top to bottom."
      beginning: "Some structure, but the order is hard to follow or the layout changes from section to section."
      progressing: "A clear structure with one inconsistency."
      proficient: "The notebook follows the stage order with a heading per stage, runs top to bottom without edits, and formatting is consistent."
    - weight: 3
      description: "Naming"
      preemerging: "Files and code have default or unclear names (Untitled.ipynb, final2.py, x1), and the names the assignment specifies are not used."
      beginning: "Some names are clear or follow the assignment, but others are generic, or the naming style is inconsistent."
      progressing: "The names the assignment specifies are followed (for example A1, A2, Z, w, b and v), and any other names are clear and use one convention throughout, with one exception."
      proficient: "The names the assignment specifies are followed (for example A1, A2, Z, w, b and v), and any other names are clear and use one convention throughout. No particular convention is required."
    - weight: 10
      description: "Use of first-draft feedback"
      preemerging: "No sign that the first-draft feedback was read, and the revision does not mention it."
      beginning: "The feedback is mentioned, but the revision changes little."
      progressing: "The revision changes things in response to the feedback, and a short note says what changed and why."
      proficient: "The revision responds to the feedback throughout, and a short reflection says what changed, what did not, and why."
tags:
  - ai
---

# Overview

In this lab we will walk through training a neural network to learn the bitwise XOR function using three stages:

1. **Playground Walkthrough (no coding):** Train a tiny neural net on XOR in TensorFlow Playground and **read off** the weights.
2. **From Weights → Formula:** Use those weights to write an explicit formula for <span>\\(Z = \operatorname{XOR}(A_1, A_2)\\)</span> via hidden neurons.
3. **Linear Estimator (coding):** Fit a **linear** model to the XOR truth table; evaluate performance vs. the neural net, and discuss why checking **two accuracies** is useful.

---

## The XOR Function

The **exclusive OR (XOR)** is a classic logical function that outputs **true (1)** when exactly one of its two inputs is true, and **false (0)** otherwise. It is often denoted as: <span>\\(Z = A_1 \oplus A_2\\)</span>, where <span>\\(A_1, A_2 \in \(0,1\)\\)</span>.

XOR is fundamental in AI and machine learning because it is **not linearly separable**: no single straight line (or hyperplane) can perfectly classify XOR in the input space. This property makes it a canonical example for demonstrating the need for **nonlinear models** and **hidden layers** in neural networks.

### XOR Truth Table

| <span>\\(A_1\\)</span>   |   <span>\\(A_2\\)</span> |   <span>\\(Z = A_1 \oplus A_2\\)</span>  |
|---------|---------|-------------------------|
|    0    |    0    |            0            |
|    0    |    1    |            1            |
|    1    |    0    |            1            |
|    1    |    1    |            0            |

### Key Observations
- XOR outputs **1** when inputs differ, **0** when they are the same.
- A single linear classifier cannot solve XOR.
- Adding nonlinear transformations or hidden units allows a neural network to represent XOR correctly.

---

## Stage 1 — TensorFlow Playground: Solve XOR and Read the Weights 

Open this preset link to the XOR dataset:

<https://playground.tensorflow.org/#activation=tanh&batchSize=10&dataset=xor&regDataset=reg-plane&learningRate=0.03&regularizationRate=0&noise=0&networkShape=4,2&seed=0.40997&showTestData=false&discretize=false&percTrainData=50&x=true&y=true&xTimesY=false&xSquared=false&ySquared=false&cosX=false&sinX=false&cosY=false&sinY=false&collectStats=false&problem=classification&initZero=false&hideText=false>

**Instructions**

1. Click **Play** and let it train until training loss stabilizes (or accuracy <span>\\(> 0.95\\)</span>).  
2. **Pause** training. Click on each hidden neuron to view its **incoming weights** (from <span>\\(A_1\\)</span> and <span>\\(A_2\\)</span>) and its **bias**. Record these in your notes:  
   <span>\\(h_j = \tanh(w_{j1} A_1 + w_{j2} A_2 + b_j)\\)</span>.
3. Click the output neuron to view **outgoing weights** <span>\\(v_j\\)</span> from hidden neurons and output bias <span>\\(c\\)</span>. Record:  
   <span>\\(\hat{Z} = \sigma\big(\sum_j v_j h_j + c\big)\\)</span>.
4. Sketch the **decision regions** you see. Which hidden neurons carve out which quadrants? How does the output combine them to realize XOR?

**Checkpoint (report briefly):**
- Write the specific numeric formula you see (fill in your <span>\\(w_{j1}, w_{j2}, b_j, v_j, c\\)<\span>).
- Explain (in your own words) how two perpendicular hidden hyperplanes make XOR possible.

---

## Stage 2 — From Weights to an Explicit XOR Formula 

We now turn the Playground parameters into an explicit function that maps <span>\\((A_1, A_2) \in \(0,1\)^2\\)</span> to <span>\\(Z\in\(0,1\)\\)</span>.

**Given** your recorded parameters:

- Hidden units: <span>\\(h_j = \tanh(w_{j1} A_1 + w_{j2} A_2 + b_j)\\)</span>.
- Output: <span>\\(\hat{Z} = \sigma\Big(\sum_j v_j h_j + c\Big)\\)</span>.

**Tasks**

1. Substitute <span>\\(A_1, A_2\in\(0,1\)\\)</span> and compute <span>\\(h_j\\)</span> for the **four truth‑table inputs**:  
   <span>\\((0,0), (0,1), (1,0), (1,1)\\)</span>.
2. Evaluate <span>\\(\hat{Z}\\)</span> for all four inputs and threshold at 0.5 to obtain predicted bits. Confirm XOR is realized.
3. (Optional) Use the **sign approximation** for <span>\\(\tanh\\)</span> to reason geometrically: the hidden neurons implement two half‑planes that, when linearly combined, produce XOR.

**Deliverable:** A concise **formula** filled with your numeric weights, plus a **table** of the four evaluations.

---

## Stage 3 — Linear Function Estimator on XOR 

In this part you will train a **linear model** <span>\\(\hat{Z} = w_1 A_1 + w_2 A_2 + b\\)</span> on the XOR truth table and evaluate it. 

### 3.1 Data: XOR Truth Table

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

### 3.2 Linear Estimator (MSE fit)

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

**Checkpoint:** Does the **linear** model achieve zero error on the four truth‑table points? Why/why not? (Recall: XOR is **not** linearly separable).  How can you modify this code to perform better?

#### Revising the Linear classifier

Modify this code to use two layers, and to use a ReLU activation function.  What happens?

### 3.3 Evaluate Two Accuracies 

1. **Generalization accuracy** on *new random test points* sampled from <span>\\(\(0,1\)^2\\)</span>.
2. **Self‑consistency accuracy**: Feed the **original truth‑table inputs** through your **trained Playground neural net** *without labels* and compare its predictions with the ground truth.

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

def neural net_playground_predict(A1, A2):
    # TODO: Replace the placeholders with your recorded weights from Stage 1.
    # Example with H hidden units, tanh in hidden, sigmoid at output.
    # h_j = tanh(wj1*A1 + wj2*A2 + bj); Z_hat = sigmoid(sum_j vj*h_j + c)
    # Fill: wj1, wj2, bj, vj, c using your Playground values.
    raise NotImplementedError

# Evaluate on the four truth-table points
from math import isclose
sig_neural net = []
for a1, a2, z in zip(X_tt[:,0], X_tt[:,1], Z_tt):
    # TODO: zhat = neural net_playground_predict(a1, a2)
    # TODO: sig_neural net.append( (zhat >= 0.5) == (z == 1.0) )
    pass

# TODO: acc_neural net_truth = np.mean(sig_neural net)
# print("neural net accuracy on original truth-table inputs:", acc_neural net_truth)
```

**Questions to answer in your report**
- Why is it useful to compute **both** accuracies? What might it mean if the linear model’s random‑test accuracy is high but the neural net’s truth‑table accuracy is low (or vice versa)? Consider overfitting, calibration thresholds (0.5), and numerical quirks.
- If your neural net and linear accuracies differ, which model’s behavior do you trust more for XOR, and why?

---

## Stage 4 — Make Linear Work via Feature Engineering

The XOR function is **not linearly separable** in the original input space defined by the two binary features <span>\\(A_1\\)</span> and <span>\\(A_2\\)</span>. No straight line in the <span>\\((A_1,A_2)\\)</span> plane can cleanly divide the points labeled “1” (the off-diagonal) from those labeled “0” (the diagonal). This is why a simple linear model fails, even if it is trained optimally.

### Adding Interaction Features

By introducing the **interaction feature** <span>\\(A_1 \cdot A_2\\)</span>, we are effectively **lifting the data into a higher-dimensional space**: <span>\\(X_{\text{aug}} = \big(A_1,\; A_2,\; A_1\cdot A_2\big)\\)</span>.

In this augmented feature space, a linear model is no longer constrained to operate only on the raw inputs. The product term captures the logical “AND” relationship between the two inputs, which is precisely the nonlinearity needed to represent XOR.  

- When both <span>\\(A_1=1\\)</span> and <span>\\(A_2=1\\)</span>, the interaction term is 1; otherwise, it is 0.  
- This allows the linear model in the augmented space to distinguish the <span>\\((1,1)\\)</span> case from the <span>\\((1,0)\\)</span> and <span>\\((0,1)\\)</span> cases, something impossible in the original two-dimensional input space.

In other words, the **linear separator in augmented space corresponds to a nonlinear separator in the original space**. This is a classical example of the **kernel trick** intuition: you can solve a non-linear problem by embedding it into a feature space where it becomes linearly separable.  Another approach is to use a non-linear activation function like the `relu`, as we have done before.

**What to do:** Add the interaction feature <span>\\(A_1\cdot A_2\\)</span> (or a nonlinear basis) so that a linear model in the **augmented** space can fit XOR.

```python
# Concatenate (np.c_) a column to the end of the X_tt truth table
# This will be a new data feature: the product of X_tt[0] and X_tt[1]
X_aug = np.c_[X_tt, (X_tt[:,0]*X_tt[:,1])]

# Re‑fit linear model on augmented features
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
print("Augmented‑linear accuracy on XOR truth table:", (pred == Z_tt).mean())
print(f"Augmented formula: Z_hat = {w[0]:.3f}*A1 + {w[1]:.3f}*A2 + {w[2]:.3f}*(A1*A2) + {b:.3f}")
```

**Question:** how might this new feature influence your ability to classify the XOR truth table using a linear function?  What might that formula be?  It will be of the form `b + w1 * x1 + w2 * x2 + w3 * x3` where `x3 = x1 * x2`.  What might `b` and the `wi` weight values be?  Note that you can allow rounding to the nearest integer, so if you obtain a value of `0.5` or above, you can round that to `1`, and round smaller values to `0`.

### Representation vs. Learning

- **Representation (feature engineering):** By hand, we engineered the new feature <span>\\(A_1 \cdot A_2\\)</span>. This makes XOR linearly solvable, but only because we already *knew* what feature to add. In early machine learning practice, much effort went into designing clever features for each domain (e.g., polynomial expansions, Fourier bases, image descriptors).

- **Learning (neural networks):** A neural network learns its own internal “features.” In Stage 1, the hidden neurons applied nonlinear activations (tanh) to affine combinations of <span>\\(A_1\\)</span> and <span>\\(A_2\\)</span>. These hidden activations **implicitly created new feature spaces**, such as “is <span>\\(A_1\\)</span> positive but <span>\\(A_2\\)</span> negative?” or “are both inputs large?”—which are nonlinear partitions of the input space. By combining them, the network effectively invented an internal representation equivalent to the engineered <span>\\(A_1 \cdot A_2\\)</span> feature, but without us needing to guess it.

### Reflection
- What does this say about **representation** vs. **learning**? How does the neural net implicitly learn useful features that make XOR linearly solvable at the output layer, versus how we provide input features to the neural net?

---

## What to Turn In

1. **Notes** with your recorded Playground weights, explicit formula, and truth‑table evaluation.  
2. **Code** for Stage 3 and Stage 4.  
3. A **short report** (1–2 pages) answering the Checkpoint questions and discussing accuracy differences and their meaning.
4. Submit everything as one ZIP file on the course Learning Management System (Canvas). Submit one ZIP per student.
5. Name files clearly and use the same naming convention throughout. This page requires no particular names.
6. Do not include downloaded datasets, model checkpoints, virtual environments, `__pycache__`, `.ipynb_checkpoints`, or OS and IDE files (`.DS_Store`, `.idea`, `.vscode`). If you submit a Git repository, add a `.gitignore` for them.
