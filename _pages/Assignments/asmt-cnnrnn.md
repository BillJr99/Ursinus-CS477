---
layout: assignment
permalink: Assignments/CNN_RNN
title: "Assignment: Convolutional and Recurrent Neural Networks - From Scratch, with Libraries, and a Creative Challenge"

info:
  points: 100
  goals:
    - Understand the mathematical and computational foundations of CNNs and RNNs.
    - Implement basic convolutional and recurrent networks from scratch using PyTorch or NumPy.
    - Train CNNs and RNNs using library APIs on real-world datasets.
    - Solve a creative problem requiring temporal or spatial modeling with deep networks.
  purpose: "To see how CNNs pick out spatial patterns and RNNs carry state through a sequence, by coding the core pieces yourself, training library models, and combining the two on a problem of your own."
  tilt:
    task: "Code a convolution layer and an RNN cell from scratch, train a CNN and a character RNN with PyTorch, then build a CNN-RNN hybrid on a moving-dot dataset."
    criteria: "I look for code that runs and matches what you checked by hand, figures you explain in words, and a discussion that ties your design choices to the loss curves you saw."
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
        three: "The names the assignment specifies are followed, and any other names are clear and use one convention throughout."
  rubric:
    - weight: 8
      description: "Stages 1.1 and 1.2: synthetic image dataset and manual convolution layer (forward pass)"
      preemerging: "Your synthetic dataset and manual 2D convolution forward pass is incomplete or does not run."
      beginning: "Your synthetic dataset and manual 2D convolution forward pass runs but its results do not agree with a known filter applied to a small image, computed by hand, or the answer is hardcoded."
      progressing: "Your synthetic dataset and manual 2D convolution forward pass runs and its results agree with a known filter applied to a small image, computed by hand, with one small defect or missing check."
      proficient: "Your synthetic dataset and manual 2D convolution forward pass runs, its results agree with a known filter applied to a small image, computed by hand, and your submission shows how you verified it."
    - weight: 5
      description: "Stage 1: visualized activations for random filters"
      preemerging: "The figure of activation maps for several random filters is missing, or has no axis labels or legend."
      beginning: "The figure of activation maps for several random filters is labeled but does not show the filters and the input image."
      progressing: "The figure of activation maps for several random filters is labeled and shows the filters and the input image, with one unclear part."
      proficient: "The figure of activation maps for several random filters is labeled, shows the filters and the input image, and your write-up refers to it."
    - weight: 9
      description: "Stage 2: PyTorch CNN trained on MNIST with test accuracy"
      preemerging: "Your PyTorch CNN training loop and test evaluation is incomplete or does not run."
      beginning: "Your PyTorch CNN training loop and test evaluation runs but its results do not agree with a reported test accuracy and a training loss curve, or the answer is hardcoded."
      progressing: "Your PyTorch CNN training loop and test evaluation runs and its results agree with a reported test accuracy and a training loss curve, with one small defect or missing check."
      proficient: "Your PyTorch CNN training loop and test evaluation runs, its results agree with a reported test accuracy and a training loss curve, and your submission shows how you verified it."
    - weight: 10
      description: "Stage 3: RNN cell from scratch for sequence prediction"
      preemerging: "Your vanilla RNN cell and next-value prediction on the sine sequence is incomplete or does not run."
      beginning: "Your vanilla RNN cell and next-value prediction on the sine sequence runs but its results do not agree with a forward pass on a small case that you checked by hand, or the answer is hardcoded."
      progressing: "Your vanilla RNN cell and next-value prediction on the sine sequence runs and its results agree with a forward pass on a small case that you checked by hand, with one small defect or missing check."
      proficient: "Your vanilla RNN cell and next-value prediction on the sine sequence runs, its results agree with a forward pass on a small case that you checked by hand, and your submission shows how you verified it."
    - weight: 5
      description: "Stage 3 checkpoint: another periodic input and its hidden dynamics"
      preemerging: "The figure of hidden state trajectories for a second periodic pattern is missing, or has no axis labels or legend."
      beginning: "The figure of hidden state trajectories for a second periodic pattern is labeled but does not show how the hidden dynamics change from the sine input."
      progressing: "The figure of hidden state trajectories for a second periodic pattern is labeled and shows how the hidden dynamics change from the sine input, with one unclear part."
      proficient: "The figure of hidden state trajectories for a second periodic pattern is labeled, shows how the hidden dynamics change from the sine input, and your write-up refers to it."
    - weight: 9
      description: "Stage 4: character-level RNN or LSTM and generated text"
      preemerging: "Your nn.RNN or nn.LSTM text model and its recursive generation is incomplete or does not run."
      beginning: "Your nn.RNN or nn.LSTM text model and its recursive generation runs but its results do not agree with generated text samples and a training loss curve, or the answer is hardcoded."
      progressing: "Your nn.RNN or nn.LSTM text model and its recursive generation runs and its results agree with generated text samples and a training loss curve, with one small defect or missing check."
      proficient: "Your nn.RNN or nn.LSTM text model and its recursive generation runs, its results agree with generated text samples and a training loss curve, and your submission shows how you verified it."
    - weight: 9
      description: "Stage 5: CNN-RNN hybrid on the motion dataset"
      preemerging: "Your motion dataset code and the hybrid model trained for 10 to 20 epochs is incomplete or does not run."
      beginning: "Your motion dataset code and the hybrid model trained for 10 to 20 epochs runs but its results do not agree with training loss and accuracy plots, or the answer is hardcoded."
      progressing: "Your motion dataset code and the hybrid model trained for 10 to 20 epochs runs and its results agree with training loss and accuracy plots, with one small defect or missing check."
      proficient: "Your motion dataset code and the hybrid model trained for 10 to 20 epochs runs, its results agree with training loss and accuracy plots, and your submission shows how you verified it."
    - weight: 6
      description: "Stage 5: learned filters or hidden trajectories, and the effect of sequence length T"
      preemerging: "Your discussion of the learned filters or hidden trajectories and the sequence length experiment (the trade-offs of T) is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the learned filters or hidden trajectories and the sequence length experiment (the trade-offs of T) describes your results but does not tie them to a plot, table or number from your run."
      progressing: "Your discussion of the learned filters or hidden trajectories and the sequence length experiment (the trade-offs of T) cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of the learned filters or hidden trajectories and the sequence length experiment (the trade-offs of T) cites specific results, explains the cause, and says what you would change or test next."
    - weight: 5
      description: "Discussion of architectural choices, convergence and challenges"
      preemerging: "Your discussion of your architecture choices, convergence behavior and challenges is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of your architecture choices, convergence behavior and challenges describes your results but does not tie them to a plot, table or number from your run."
      progressing: "Your discussion of your architecture choices, convergence behavior and challenges cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your architecture choices, convergence behavior and challenges cites specific results, explains the cause, and says what you would change or test next."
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
      proficient: "One submission, as one ZIP file on Canvas, with the right file types, and every link opens."
    - weight: 4
      description: "Documented"
      preemerging: "Almost no comments or notes, and a reader cannot tell how to run your work."
      beginning: "Some comments or notes, but a reader cannot tell what each stage does or how to run it."
      progressing: "Code has docstrings or comments on each function, markdown notes explain each stage, and seeds, model sizes and library versions are listed, with one gap."
      proficient: "Code has docstrings or comments on each function, markdown notes explain each stage, seeds, model sizes and library versions are listed, and a reader can run it from the instructions alone."
    - weight: 3
      description: "All required files included"
      preemerging: "More than half of the items in What to Turn In are missing."
      beginning: "One or two required items are missing, empty, or will not open."
      progressing: "Every required item is present and opens, but one is incomplete."
      proficient: "Every item in What to Turn In is present, opens, and is complete: the notebook or scripts (CNN from scratch and with a library, RNN from scratch and with a library, and the hybrid model), the training plots, the written discussion, and your seed and model size notes."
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
      preemerging: "Files and code have default or unclear names (Untitled.ipynb, final2.py, x1), and the names the starter code uses are not kept."
      beginning: "Some names are clear or follow the starter code, but others are generic, or the naming style is inconsistent."
      progressing: "The names in the starter code are kept (for example conv2d_manual, rnn_step, SimpleCNN, CharRNN, CNN_RNN and make_motion_dataset), and any other names are clear and use one convention throughout, with one exception."
      proficient: "The names in the starter code are kept (for example conv2d_manual, rnn_step, SimpleCNN, CharRNN, CNN_RNN and make_motion_dataset), and any other names are clear and use one convention throughout. No particular convention is required for your files."
    - weight: 10
      description: "Use of the feedback on your first draft"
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

## What to Do

**Workload:** about 12 to 16 hours (estimate; four implementations plus MNIST training and the hybrid). Hand-checked convolution and recurrent steps with real output are in [the CNN-RNN tutorial](https://www.billmongan.com/Ursinus-CS477/Tutorials/CnnRnn).

CNNs find patterns in space, and RNNs carry memory through time. We build each from scratch, train library versions, and then combine them. Use one notebook, keep the Stage 0 seed, and note your model sizes and library versions.

### Stage 0: Set up

```python
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
torch.manual_seed(42)
```

### Stage 1: A convolution layer from scratch

1. Build the toy images: a noisy square or a noisy diagonal line.
2. Run the 2D convolution forward pass on a small image and a known filter, and check it against a result you compute on paper.
3. **Checkpoint:** show activation maps for several random filters beside the input image.

**You should see:** `make_toy_images` returns `(N, 1, size, size)` float images and `(N,)` labels, and your manual convolution matches a known filter on a small patch.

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

### Stage 2: A CNN with PyTorch on MNIST

Train the CNN below, evaluate it on the test set, and report the accuracy with a training loss curve. The loop prints one loss per epoch, so record the losses you need to draw the curve.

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

# Evaluate on the held-out test set
model.eval()
correct = total = 0
with torch.no_grad():
    for Xb, yb in test_loader:
        pred = model(Xb).argmax(dim=1)
        correct += (pred == yb).sum().item()
        total += yb.size(0)
print(f"Test accuracy: {correct/total:.4f}")
```

**You should see:** three decreasing losses and a test accuracy near 0.98 or better.
### Stage 3: An RNN cell from scratch

The cell keeps a hidden state <span>\\(h_t = \tanh(x_t W_x + h_{t-1} W_h + b)\\)</span>. Run it on the sine wave, add a next-value prediction on top of the hidden state, and check one step by hand. **Checkpoint:** swap in another periodic pattern and plot the hidden units again. How do the dynamics change?

**You should see:** one hidden unit trace per step, with the state settling into a repeating pattern when the input is periodic.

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

### Stage 4: A character-level RNN with a library

Train the model below, or swap in `nn.LSTM`. **Checkpoint:** generate text by feeding each predicted character back in, and show samples with your loss curve.

**You should see:** the loss falling over epochs and generated strings that start to resemble the training text.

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

### Stage 5: A CNN-RNN hybrid for action recognition

The CNN reads each frame of a short clip, and the LSTM reads the sequence of CNN features. In the data, a dot moves along a row or a column.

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
size = X.shape[-1]   # 16 for this dataset
model = CNN_RNN(size)
```

Pass the frame size into the model so the LSTM input width is computed from the data.

```python
class CNN_RNN(nn.Module):
    def __init__(self, size):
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

**You should see:** `make_motion_dataset` returns `(N, T, 1, size, size)` sequences, and `CNN_RNN(size)` outputs `(N, 2)` logits.

1. Train the hybrid for 10 to 20 epochs and plot the training loss and accuracy.
2. Visualize the learned filters or the hidden trajectories.
3. Change the sequence length <span>\\(T\\)</span> and discuss the trade-offs.
4. Stretch (optional): add attention or temporal pooling.
5. Discuss your architecture choices, how training converged, and what went wrong.

## What to Turn In

Submit one ZIP file per student on Canvas. Name files so they say whose work they are and which assignment they belong to, using your usual convention. This page requires no particular names.

1. Code and results for the CNN (from scratch and with a library) and the RNN (from scratch and with a library).
2. For the hybrid: the dataset code, the training plots, and your analysis of what it learned about time.
3. Your discussion of architecture choices, convergence and challenges.
4. Your random seeds, model sizes and a note on run time.

Leave out downloaded datasets, model checkpoints, virtual environments, `__pycache__`, `.ipynb_checkpoints`, and OS and IDE files (`.DS_Store`, `.idea`, `.vscode`).

## How It Is Graded

The rubric has a row for each stage, one for the discussion, and rows for timing, files and first-draft feedback.

## Self-Check

- [ ] My convolution matches a case I computed by hand.
- [ ] I reported a test accuracy and a loss curve for the CNN.
- [ ] I generated text from the character RNN.
- [ ] The hybrid trains for 10 to 20 epochs, with plots.
- [ ] The notebook runs top to bottom, and the ZIP holds only the required items.
