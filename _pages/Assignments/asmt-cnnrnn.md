---
layout: assignment
permalink: Assignments/CNN_RNN
title: "Assignment: Convolutional and Recurrent Neural Networks — From Scratch, with Libraries, and a Creative Challenge"

info:
  points: 100
  goals:
    - Understand the mathematical and computational foundations of CNNs and RNNs.
    - Implement basic convolutional and recurrent networks from scratch using PyTorch or NumPy.
    - Train CNNs and RNNs using library APIs on real-world datasets.
    - Solve a creative problem requiring temporal or spatial modeling with deep networks.
  purpose: "This assignment connects spatial feature extraction (CNNs) and temporal modeling (RNNs) to hands-on implementation. You will code core components manually, then use libraries for complex architectures, and apply them to a creative problem."
  concepts:
    - Convolution operations, padding, and receptive fields
    - Backpropagation through time (BPTT) and vanishing gradients
    - CNN and RNN architectures (Conv2D, LSTM, GRU)
    - Applications: image classification, time-series prediction, text modeling
  tasks:
    - Implement a CNN and RNN from scratch on toy datasets.
    - Use PyTorch or TensorFlow to train deep CNNs and RNNs on real data.
    - Complete a scaffolded creative problem integrating spatial and/or temporal learning.
  first_draft:
    description: "A short first draft, scored 1 to 3 in each category. Submit it by its due date and use the feedback in your final draft."
    rubric:
      - description: "Stage 1 CNN pieces"
        one: "No CNN code runs yet."
        two: "The dataset or the convolution layer runs, but not both."
        three: "The dataset and the manual convolution forward pass run and one activation plot is shown."
      - description: "Library models started"
        one: "No PyTorch model runs yet."
        two: "A PyTorch model is defined but not trained or evaluated."
        three: "The MNIST CNN trains and reports a test accuracy, or the RNN scratch cell runs."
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
        three: "The names the assignment specifies are followed, and any other names are clear and use one convention throughout."
  rubric:
    - weight: 10
      description: "Stages 1.1 and 1.2: synthetic image dataset and manual convolution layer (forward pass)"
      preemerging: "Your code for the synthetic dataset and the manual 2D convolution forward pass is incomplete or does not run."
      beginning: "Your code for the synthetic dataset and the manual 2D convolution forward pass runs but gives wrong results when checked against a known filter on a small image computed by hand, or you hardcoded the answer."
      progressing: "Your code for the synthetic dataset and the manual 2D convolution forward pass runs and gives correct results when checked against a known filter on a small image computed by hand, with one small defect or missing check."
      proficient: "Your code for the synthetic dataset and the manual 2D convolution forward pass runs and gives correct results when checked against a known filter on a small image computed by hand, and your submission shows how you verified it."
    - weight: 5
      description: "Stage 1: visualized activations for random filters"
      preemerging: "Your figure for the activation maps for several random filters is missing, or has no axis labels or legend."
      beginning: "Your figure for the activation maps for several random filters is labeled but does not show the filters and the input image."
      progressing: "Your figure for the activation maps for several random filters is labeled and shows the filters and the input image, with one unclear part."
      proficient: "Your figure for the activation maps for several random filters is labeled, shows the filters and the input image, and your written discussion refers to it."
    - weight: 9
      description: "Stage 2: PyTorch CNN trained on MNIST with test accuracy"
      preemerging: "Your code for the PyTorch CNN training loop and test evaluation is incomplete or does not run."
      beginning: "Your code for the PyTorch CNN training loop and test evaluation runs but gives wrong results when checked against a reported test accuracy and a training loss curve, or you hardcoded the answer."
      progressing: "Your code for the PyTorch CNN training loop and test evaluation runs and gives correct results when checked against a reported test accuracy and a training loss curve, with one small defect or missing check."
      proficient: "Your code for the PyTorch CNN training loop and test evaluation runs and gives correct results when checked against a reported test accuracy and a training loss curve, and your submission shows how you verified it."
    - weight: 10
      description: "Stage 3: RNN cell from scratch for sequence prediction"
      preemerging: "Your code for the vanilla RNN cell and next-value prediction on the sine sequence is incomplete or does not run."
      beginning: "Your code for the vanilla RNN cell and next-value prediction on the sine sequence runs but gives wrong results when checked against a forward pass that matches your hand-checked small case, or you hardcoded the answer."
      progressing: "Your code for the vanilla RNN cell and next-value prediction on the sine sequence runs and gives correct results when checked against a forward pass that matches your hand-checked small case, with one small defect or missing check."
      proficient: "Your code for the vanilla RNN cell and next-value prediction on the sine sequence runs and gives correct results when checked against a forward pass that matches your hand-checked small case, and your submission shows how you verified it."
    - weight: 5
      description: "Stage 3 checkpoint: another periodic input and its hidden dynamics"
      preemerging: "Your figure for the hidden state trajectories for a second periodic pattern is missing, or has no axis labels or legend."
      beginning: "Your figure for the hidden state trajectories for a second periodic pattern is labeled but does not show how the hidden dynamics change from the sine input."
      progressing: "Your figure for the hidden state trajectories for a second periodic pattern is labeled and shows how the hidden dynamics change from the sine input, with one unclear part."
      proficient: "Your figure for the hidden state trajectories for a second periodic pattern is labeled, shows how the hidden dynamics change from the sine input, and your written discussion refers to it."
    - weight: 9
      description: "Stage 4: character-level RNN or LSTM and generated text"
      preemerging: "Your code for the nn.RNN or nn.LSTM text model and recursive generation is incomplete or does not run."
      beginning: "Your code for the nn.RNN or nn.LSTM text model and recursive generation runs but gives wrong results when checked against generated text samples and a training loss curve, or you hardcoded the answer."
      progressing: "Your code for the nn.RNN or nn.LSTM text model and recursive generation runs and gives correct results when checked against generated text samples and a training loss curve, with one small defect or missing check."
      proficient: "Your code for the nn.RNN or nn.LSTM text model and recursive generation runs and gives correct results when checked against generated text samples and a training loss curve, and your submission shows how you verified it."
    - weight: 9
      description: "Stage 5: CNN-RNN hybrid on the motion dataset"
      preemerging: "Your code for the dataset code and the hybrid model trained for 10 to 20 epochs is incomplete or does not run."
      beginning: "Your code for the dataset code and the hybrid model trained for 10 to 20 epochs runs but gives wrong results when checked against training loss and accuracy plots, or you hardcoded the answer."
      progressing: "Your code for the dataset code and the hybrid model trained for 10 to 20 epochs runs and gives correct results when checked against training loss and accuracy plots, with one small defect or missing check."
      proficient: "Your code for the dataset code and the hybrid model trained for 10 to 20 epochs runs and gives correct results when checked against training loss and accuracy plots, and your submission shows how you verified it."
    - weight: 6
      description: "Stage 5: learned filters or hidden trajectories, and the effect of sequence length T"
      preemerging: "Your discussion of your discussion of the visualization of learned filters or hidden trajectories and the sequence length experiment (trade-offs of T) is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the visualization of learned filters or hidden trajectories and the sequence length experiment (trade-offs of T) describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the visualization of learned filters or hidden trajectories and the sequence length experiment (trade-offs of T) cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the visualization of learned filters or hidden trajectories and the sequence length experiment (trade-offs of T) cites specific results, explains the cause, and says what you would change or test next."
    - weight: 5
      description: "Discussion of architectural choices, convergence and challenges"
      preemerging: "Your discussion of your discussion of the discussion of your architecture choices, convergence behavior and challenges is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the discussion of your architecture choices, convergence behavior and challenges describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the discussion of your architecture choices, convergence behavior and challenges cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the discussion of your architecture choices, convergence behavior and challenges cites specific results, explains the cause, and says what you would change or test next."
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
      proficient: "Every item in What to Turn In is present, opens, and is complete: the notebook or scripts (CNN scratch and library, RNN scratch and library, and the hybrid model), the training plots, the written discussion, and your seed and model size notes."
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
      progressing: "The names the assignment specifies are followed (for example conv2d_forward, SimpleRNN, MotionDataset), and any other names are clear and use one convention throughout, with one exception."
      proficient: "The names the assignment specifies are followed (for example conv2d_forward, SimpleRNN, MotionDataset), and any other names are clear and use one convention throughout. No particular convention is required."
    - weight: 10
      description: "Use of first-draft feedback"
      preemerging: "No sign that the first-draft feedback was read, and the revision does not mention it."
      beginning: "The feedback is mentioned, but the revision changes little."
      progressing: "The revision changes things in response to the feedback, and a short note says what changed and why."
      proficient: "The revision responds to the feedback throughout, and a short reflection says what changed, what did not, and why."
tags:
  - deep-learning
  - convolutional-networks
  - recurrent-networks
  - sequence-modeling
  - pytorch
---

# Overview

This assignment explores **Convolutional Neural Networks (CNNs)** and **Recurrent Neural Networks (RNNs)**. CNNs capture spatial patterns in images, while RNNs capture temporal or sequential dependencies. You will first implement simplified versions from scratch, then use modern deep learning libraries to train full models, and finally complete a creative, scaffolded project.

---

## Stage 0 — Setup

```python
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
torch.manual_seed(42)
```

---

## Stage 1 — Convolutional Neural Network (CNN) from Scratch

We implement a **2D convolution layer** and a **forward pass** for a simple CNN trained on a toy dataset.

### 1.1 Synthetic Image Dataset

```python
def make_toy_images(n=100, size=8):
    X, y = [], []
    for i in range(n):
        img = np.zeros((size, size))
        label = np.random.randint(0, 2)
        if label == 1:
            img[2:6, 2:6] = 1.0  # square pattern
        else:
            np.fill_diagonal(img, 1.0)  # diagonal line
        X.append(img + 0.1*np.random.randn(size, size))
        y.append(label)
    X = np.array(X).reshape(n, 1, size, size).astype(np.float32)
    y = np.array(y).astype(np.int64)
    return torch.tensor(X), torch.tensor(y)

X, y = make_toy_images(200)
train_loader = DataLoader(TensorDataset(X, y), batch_size=16, shuffle=True)
```

### 1.2 Manual Convolution Layer (Forward Only)

```python
def conv2d_manual(X, W, b, stride=1, padding=0):
    n_filters, _, kH, kW = W.shape
    n, c, H, W_ = X.shape
    H_out = (H - kH + 2*padding)//stride + 1
    W_out = (W_ - kW + 2*padding)//stride + 1
    out = np.zeros((n, n_filters, H_out, W_out))
    X_pad = np.pad(X, ((0,0),(0,0),(padding,padding),(padding,padding)), mode='constant')
    for i in range(H_out):
        for j in range(W_out):
            region = X_pad[:, :, i*stride:i*stride+kH, j*stride:j*stride+kW]
            for f in range(n_filters):
                out[:, f, i, j] = np.sum(region * W[f], axis=(1,2,3)) + b[f]
    return out
```

**Checkpoint:** Visualize output activations for random filters.

---

## Stage 2 — CNN with PyTorch (on MNIST)

We train a CNN using library layers for image classification.

```python
from torchvision import datasets, transforms

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_data = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(32*7*7, 64), nn.ReLU(),
            nn.Linear(64, 10)
        )
    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

model = SimpleCNN()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(3):
    for Xb, yb in train_loader:
        optimizer.zero_grad()
        out = model(Xb)
        loss = criterion(out, yb)
        loss.backward(); optimizer.step()
    print(f"Epoch {epoch+1}, loss={loss.item():.4f}")
```

**Checkpoint:** Evaluate on the test set and report accuracy.

---

## Stage 3 — Recurrent Neural Network (RNN) from Scratch (Sequence Prediction)

We will implement a **vanilla RNN cell** for sequence modeling (e.g., predicting the next symbol in a sequence).

```python
def rnn_step(x_t, h_prev, Wx, Wh, b):
    return np.tanh(np.dot(x_t, Wx) + np.dot(h_prev, Wh) + b)

Wx = np.random.randn(1, 16) * 0.1
Wh = np.random.randn(16, 16) * 0.1
b = np.zeros((1,16))
h = np.zeros((1,16))

seq = np.sin(np.linspace(0, 3*np.pi, 30)).reshape(-1,1)
hs = []
for x_t in seq:
    h = rnn_step(x_t, h, Wx, Wh, b)
    hs.append(h)
plt.plot([h[0,0] for h in hs]); plt.title("Hidden Unit Activation Over Time"); plt.show()
```

**Checkpoint:** Replace the sine input with another periodic pattern and observe hidden dynamics.

---

## Stage 4 — RNN with Libraries (Text Generation)

We train a small **character-level RNN** using `nn.RNN` or `nn.LSTM` to generate text.

```python
text = "hello world from cnn and rnn assignment"
chars = sorted(set(text))
stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for ch,i in stoi.items()}

data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
seq_len = 10
X = []; y = []
for i in range(len(data) - seq_len):
    X.append(data[i:i+seq_len])
    y.append(data[i+seq_len])
X, y = torch.stack(X), torch.tensor(y)
loader = DataLoader(TensorDataset(X, y), batch_size=16, shuffle=True)

class CharRNN(nn.Module):
    def __init__(self, vocab_size, hidden_size=64):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.rnn = nn.RNN(hidden_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)
    def forward(self, x, h0=None):
        x = self.embed(x)
        out, h = self.rnn(x, h0)
        out = self.fc(out[:,-1,:])
        return out, h

model = CharRNN(len(chars))
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

for epoch in range(50):
    for xb, yb in loader:
        optimizer.zero_grad()
        out, _ = model(xb)
        loss = criterion(out, yb)
        loss.backward(); optimizer.step()
    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss={loss.item():.3f}")
```

**Checkpoint:** Generate text by feeding the model’s predictions recursively.

---

## Stage 5 — Creative Mini-Project: **CNN–RNN Hybrid for Action Recognition (Scaffold)**

Design a **spatiotemporal classifier** combining CNNs and RNNs. Each sample is a short sequence of frames (e.g., moving dot patterns).

### 5.1 Data Scaffold

```python
def make_motion_dataset(n=200, T=5, size=16):
    X, y = [], []
    for i in range(n):
        cls = np.random.randint(0, 2)
        seq = np.zeros((T, 1, size, size))
        pos = np.random.randint(2, size-2)
        for t in range(T):
            if cls == 0:
                seq[t, 0, pos, 2+t] = 1.0
            else:
                seq[t, 0, 2+t, pos] = 1.0
        X.append(seq + 0.05*np.random.randn(*seq.shape))
        y.append(cls)
    return torch.tensor(np.array(X), dtype=torch.float32), torch.tensor(y)

X, y = make_motion_dataset()
```

### 5.2 Model Scaffold

```python
class CNN_RNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.rnn = nn.LSTM(8*(size//2)*(size//2), 32, batch_first=True)
        self.fc = nn.Linear(32, 2)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B*T, C, H, W)
        feat = self.cnn(x).view(B, T, -1)
        out, _ = self.rnn(feat)
        return self.fc(out[:,-1,:])
```

**Tasks:**
1. Train the CNN–RNN model on the motion dataset for 10–20 epochs.  
2. Visualize learned filters or hidden trajectories.  
3. Experiment with sequence length $T$ and discuss trade-offs.  
4. (Stretch) Add attention or temporal pooling.

---

## What to Turn In

1. Code and results for **CNN (scratch + library)** and **RNN (scratch + library)**.  
2. For the creative hybrid model: dataset code, training plots, and an analysis of temporal representations.  
3. Discussion of architectural choices, convergence, and challenges.  
4. Reproducibility: random seeds, model sizes, and runtime considerations.
5. Submit everything as one ZIP file on the course Learning Management System (Canvas). Submit one ZIP per student.
6. Name files clearly and use the same naming convention throughout. This page requires no particular names.
7. Do not include downloaded datasets, model checkpoints, virtual environments, `__pycache__`, `.ipynb_checkpoints`, or OS and IDE files (`.DS_Store`, `.idea`, `.vscode`). If you submit a Git repository, add a `.gitignore` for them.

---
