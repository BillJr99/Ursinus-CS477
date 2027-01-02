---
layout: assignment
permalink: Assignments/XOREstimator
title: "Assignment: XOR Formula Estimator (Step-by-Step Tutorial)"

info:
  points: 100
  goals:
    - Understand why XOR is not linearly separable and how a small neural net solves it.
    - Read weights/biases from an interactive model (TensorFlow Playground) to derive an explicit formula.
    - Fit a linear estimator to XOR, evaluate failure modes, and reason about feature engineering.
  purpose: "To see why a linear model cannot learn XOR, how a small neural network does, and how adding one nonlinear feature lets a linear model solve it."
  tilt:
    task: "Read the weights of a tiny neural network on XOR, write them as a formula, fit a linear model, and fix it with a new feature."
    criteria: "I look for numbers you recorded yourself, calculations that match the network, and explanations in your own words."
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
        three: "The names the assignment specifies are followed (for example A1, A2, Z, w, b and v), and any other names are clear and use one convention throughout."
  rubric:
    - weight: 8
      description: "Stage 1: Playground weights and biases recorded"
      preemerging: "Fewer than half of the weights and biases are recorded."
      beginning: "Most are recorded, but several are missing or not labeled by neuron."
      progressing: "All are recorded, with one missing label or mistake."
      proficient: "Every hidden-neuron weight and bias, and the output weights and bias, are recorded and labeled."
    - weight: 8
      description: "Stage 1: numeric formula, decision regions and the two-hyperplane explanation"
      preemerging: "A formula or sketch only, with no explanation."
      beginning: "A numeric formula and a sketch, but the explanation of how two hidden hyperplanes make XOR possible is missing or wrong."
      progressing: "Formula, sketch and explanation, with one gap."
      proficient: "A formula with your numbers, a labeled decision-region sketch, and an explanation in your own words of how two hidden hyperplanes make XOR possible."
    - weight: 8
      description: "Stage 2: hidden activations for the four truth-table inputs"
      preemerging: "Fewer than two of the four inputs are computed."
      beginning: "All four are attempted, but more than one has an arithmetic error."
      progressing: "All four are computed, with one arithmetic slip."
      proficient: "All four sets of hidden activations are computed correctly and shown in a table."
    - weight: 7
      description: "Stage 2: output for all four inputs, threshold at 0.5, and the formula and table"
      preemerging: "Outputs for fewer than all four inputs."
      beginning: "All four outputs, but the threshold or the comparison with XOR is wrong."
      progressing: "All four outputs are thresholded at 0.5 and compared with XOR, with one slip."
      proficient: "All four outputs are thresholded at 0.5 and compared with XOR, with the formula filled in with your numbers and a table of the four evaluations."
    - weight: 8
      description: "Stage 3: linear estimator fit to the XOR truth table, and the checkpoint answer"
      preemerging: "The linear fit is incomplete or does not run."
      beginning: "It runs, but the checkpoint answer (zero error or not, and why) is missing or wrong."
      progressing: "It runs and the checkpoint answer is correct, with one gap in the reason."
      proficient: "It runs, reports the loss and the fitted formula, and the checkpoint answer is correct with a reason."
    - weight: 6
      description: "Stage 3: revised model with two layers and a ReLU activation"
      preemerging: "Not attempted."
      beginning: "The code is changed, but it does not run, or you do not say what happened."
      progressing: "It runs and you say what happened, with one gap."
      proficient: "It runs on the truth table, and you explain what happened and why."
    - weight: 8
      description: "Stage 3.3: generalization accuracy and self-consistency accuracy"
      preemerging: "Only one accuracy is computed."
      beginning: "Both are computed, but the function still has TODOs or the test points are wrong."
      progressing: "Both are computed correctly, with one slip."
      proficient: "Both are computed correctly and printed, and the function uses your recorded weights."
    - weight: 5
      description: "Stage 3.3: why compute both accuracies, and which model to trust"
      preemerging: "A sentence or two with no evidence from your results."
      beginning: "Describes your results but names no plot, table or number from your run."
      progressing: "Cites specific numbers or plots from your run and explains the cause."
      proficient: "Cites specific numbers or plots, explains the cause, and says what you would change or test next."
    - weight: 6
      description: "Stage 4: interaction feature A1*A2 makes the linear model solve XOR"
      preemerging: "The feature is not added, or the code does not run."
      beginning: "The feature is added and the code runs, but the augmented model still misclassifies a truth-table point."
      progressing: "The augmented model classifies all four points, but the formula is missing or one weight is misread."
      proficient: "The augmented model classifies all four points, and you give its formula and explain the weights."
    - weight: 4
      description: "Stage 4: representation versus learning reflection"
      preemerging: "A sentence or two with no evidence from your results."
      beginning: "Describes your results but names no plot, table or number from your run."
      progressing: "Cites specific numbers or plots from your run and explains the cause."
      proficient: "Cites specific numbers or plots, explains the cause, and says what you would change or test next."
    - weight: 5
      description: "Submitted on time"
      preemerging: "Not submitted before it closes, 10 days after the due date."
      beginning: "Submitted two or more days late, before it closes. The 10% per day late penalty also applies."
      progressing: "Submitted up to one day late. The 10% late penalty also applies."
      proficient: "Submitted on or before the due date and time."
    - weight: 3
      description: "Submission logistics"
      preemerging: "Wrong place or format, or split across several submissions."
      beginning: "Right place, but a wrong file type, several submissions, or links that do not open."
      progressing: "One submission with the right file types, with one broken link."
      proficient: "One submission on Canvas, right file types, every link opens."
    - weight: 4
      description: "Documented"
      preemerging: "Almost no comments or notes."
      beginning: "Some comments, but a reader cannot tell how to run it."
      progressing: "Notes and code comments explain each stage, with one gap."
      proficient: "Notes and code comments explain each stage, and a reader can follow your calculations from the notes alone."
    - weight: 3
      description: "All required files included"
      preemerging: "More than half of the items are missing."
      beginning: "One or two items are missing, empty, or will not open."
      progressing: "Every item is present, but one is incomplete."
      proficient: "Every item in What to Turn In is present, opens, and is complete: your notes with the Playground weights, formula and truth-table evaluation, the code for Stages 3 and 4, and the 1 to 2 page report."
    - weight: 3
      description: "Nothing extraneous"
      preemerging: "Build output, a virtual environment, large data files, a secret, or several old copies."
      beginning: "Several stray items (.DS_Store, __pycache__, .ipynb_checkpoints, old versions)."
      progressing: "One or two stray files that do not affect the work."
      proficient: "Only the required items, with no checkpoints, caches, environments, data dumps, old copies or secrets."
    - weight: 3
      description: "Well organized"
      preemerging: "Notes, code and report are in no clear order."
      beginning: "Some structure, but the order is hard to follow or the layout changes from section to section."
      progressing: "A clear structure with one inconsistency."
      proficient: "Notes, code and report follow the stage order with a heading per stage, and the code runs top to bottom without edits."
    - weight: 3
      description: "Properly named"
      preemerging: "Default or unclear names (Untitled.ipynb, final2.py, x1), and the specified names are not used."
      beginning: "Some names are clear, but others are generic or the style changes from file to file."
      progressing: "Files say whose work they are and which assignment, in the same convention as your other course files, and names in code are clear and consistent. One exception."
      proficient: "Files say whose work they are and which assignment, in the same convention as your other course files, and names in code are clear and consistent."
    - weight: 8
      description: "Use of first-draft feedback"
      preemerging: "No sign the feedback was read."
      beginning: "The feedback is mentioned, but little changes."
      progressing: "The revision changes things in response to the feedback, and a short note says what changed and why."
      proficient: "The revision responds to the feedback throughout, and a short reflection says what changed, what did not, and why."
tags:
  - ai
---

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

1. Open the [XOR preset in TensorFlow Playground](https://playground.tensorflow.org/#activation=tanh&batchSize=10&dataset=xor&regDataset=reg-plane&learningRate=0.03&regularizationRate=0&noise=0&networkShape=4,2&seed=0.40997&showTestData=false&discretize=false&percTrainData=50&x=true&y=true&xTimesY=false&xSquared=false&ySquared=false&cosX=false&sinX=false&cosY=false&sinY=false&collectStats=false&problem=classification&initZero=false&hideText=false).
2. Click **Play** and let it train until the loss levels off (or accuracy is above 0.95). Then **pause**.
3. Click each hidden neuron and record its incoming weights and its bias:
   <span>\\(h_j = \tanh(w_{j1} A_1 + w_{j2} A_2 + b_j)\\)</span>.
4. Click the output neuron and record its weights from the hidden neurons and its bias:
   <span>\\(\hat{Z} = \sigma\big(\sum_j v_j h_j + c\big)\\)</span>.
5. Sketch the decision regions. Which hidden neurons carve out which quadrants, and how does the output combine them?
6. **Checkpoint:** write the numeric formula with your own values for <span>\\(w_{j1}, w_{j2}, b_j, v_j, c\\)</span>. Then explain in your own words how two perpendicular hidden hyperplanes make XOR possible.

### Stage 2: From weights to a formula

1. Use your recorded values to compute <span>\\(h_j\\)</span> for the four inputs <span>\\((0,0), (0,1), (1,0), (1,1)\\)</span>.
2. Compute <span>\\(\hat{Z}\\)</span> for each input and threshold at 0.5. Confirm the network gives XOR.
3. Optional: replace tanh with its sign to see geometrically that the hidden neurons make two half-planes whose combination is XOR.
4. **Deliverable:** your formula with the numbers filled in, and a table of the four evaluations.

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

{:start="2"}
2. The model has the form `b + w1 * x1 + w2 * x2 + w3 * x3`, where `x3 = x1 * x2`. What might `b` and each `wi` be? You may round to the nearest integer: values of 0.5 or above become 1, and smaller values become 0.
3. **Reflection:** with the hand-made feature, XOR is linearly solvable, but only because we already knew which feature to add. A neural network builds its own features in its hidden layer. In Stage 1 the tanh neurons made new features out of <span>\\(A_1\\)</span> and <span>\\(A_2\\)</span>. What does this say about representation versus learning? How does the network learn features that make XOR linearly solvable at its output layer, and how does that differ from the features we give it?
4. Submit a first draft by its due date and use its feedback in your final draft.

## What to Turn In

Submit one ZIP on Canvas per student. Name files so they say whose work they are and which assignment, in the same convention as your other course files. It holds:

1. **Notes** with your Playground weights, explicit formula, and truth-table evaluation.
2. **Code** for Stages 3 and 4.
3. A short **report** (1 to 2 pages) with your answers to the checkpoint questions and your discussion of the accuracies.

Leave out downloaded datasets, model checkpoints, virtual environments, `__pycache__`, `.ipynb_checkpoints`, and OS and IDE files (`.DS_Store`, `.idea`, `.vscode`). In a Git repository, add a `.gitignore` for them.

## How It Is Graded

The rubric has a row for each stage, then rows for timing, files, and use of the first-draft feedback.

## Self-Check

- [ ] Your recorded weights reproduce the network's output for all four inputs.
- [ ] Your answers explain, in your own words, why a line fails and what the new feature changes.
- [ ] The code runs top to bottom, and the ZIP holds only the required items.
