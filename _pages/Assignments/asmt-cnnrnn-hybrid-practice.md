---
layout: textbook
permalink: Assignments/CNNRNNHybridPractice
title: "CS477: CNN-RNN Hybrid on the Moving Dot (Optional Practice)"

info:
  purpose: "To combine a CNN frame encoder with an RNN sequence reader on a small motion dataset, and to see how the sequence length changes what the model learns."
  goals:
    - Train a CNN-RNN hybrid end to end on the moving-dot dataset.
    - Plot the training loss and accuracy.
    - Vary the sequence length and explain the trade-off.
    - Explain the architecture in terms of the loss curves.

tags:
  - deep-learning
  - convolutional-networks
  - recurrent-networks
  - optional-practice
---

> **Optional practice.** This page is optional: it is not graded and not handed in. It trains a CNN-RNN hybrid
> that reads a short clip of a moving dot and classifies the motion. Work it to check your own understanding.
> Read the CNN-RNN deck and Stages 2 and 4 of the assignment first.

## What to Do

The CNN reads each frame of a short clip, and the LSTM reads the sequence of CNN features. In the data, a dot
moves along a row or a column.

```python
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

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

model = CNN_RNN(size)
```

**You should see:** `make_motion_dataset` returns `(N, T, 1, size, size)` sequences, and `CNN_RNN(size)` outputs
`(N, 2)` logits.

Train the hybrid for 10 to 20 epochs and plot the training loss and accuracy.

```python
import torch
from sklearn.model_selection import train_test_split

torch.manual_seed(0)
X, y = make_motion_dataset(n=400, T=5, size=16)
size = X.shape[-1]

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)
train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=32, shuffle=True)
test_loader = DataLoader(TensorDataset(Xte, yte), batch_size=32, shuffle=False)

model = CNN_RNN(size)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

train_losses, test_accs = [], []
for epoch in range(15):
    model.train()
    for Xb, yb in train_loader:
        optimizer.zero_grad()
        out = model(Xb)
        loss = criterion(out, yb)
        loss.backward(); optimizer.step()
    train_losses.append(loss.item())
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for Xb, yb in test_loader:
            pred = model(Xb).argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)
    acc = correct / total
    test_accs.append(acc)
    print(f"Epoch {epoch+1:2d}  loss={loss.item():.4f}  test acc={acc:.4f}")

plt.plot(train_losses, marker="o", label="train loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("CNN-RNN hybrid training loss"); plt.legend(); plt.show()

plt.plot(test_accs, marker="o")
plt.xlabel("Epoch"); plt.ylabel("Test accuracy"); plt.title("CNN-RNN hybrid test accuracy"); plt.show()
```

**You should see:** the loss falls from 0.6604 to 0.0058 over the 15 epochs and the test accuracy reaches
1.0000 by epoch 9 (seed 0).

## Try This

1. Visualize the learned filters or the hidden trajectories.
2. Change the sequence length <span>\\(T\\)</span> and discuss the trade-offs.
3. Add attention or temporal pooling and compare the curves.
4. Explain your architecture choices, how training converged, and what went wrong.
