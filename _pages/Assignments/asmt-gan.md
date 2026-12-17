---
layout: assignment
permalink: Assignments/GAN
title: "Assignment: Generative Adversarial Networks (GAN) — From Scratch and with Libraries"

info:
  points: 100
  goals:
    - Understand the adversarial training framework of GANs and their min–max objective.
    - Implement a simple GAN from scratch using PyTorch or TensorFlow for a 1D or 2D toy dataset.
    - Use a library-based GAN (DCGAN) on image data and evaluate generated samples.
    - Design and execute a creative GAN experiment for a novel dataset.
  purpose: "This assignment builds deep intuition for the adversarial game between generator and discriminator networks. You will implement GANs from scratch, explore convergence challenges, and apply them to creative data generation tasks."
  concepts:
    - Min–max optimization and adversarial dynamics
    - Generator and discriminator architectures
    - Mode collapse and convergence
    - Evaluation of generative quality (FID, visual inspection)
  tasks:
    - Implement a GAN from scratch for a toy dataset.
    - Train a DCGAN on MNIST or similar data using a deep learning library.
    - Design a creative generative task using the GAN framework.
  first_draft:
    description: "A short first draft, scored 1 to 3 in each category. Submit it by its due date and use the feedback in your final draft."
    rubric:
      - description: "Stage 1 toy GAN running"
        one: "The toy data or the GAN models do not run yet."
        two: "The models are defined, but the training loop does not complete."
        three: "The toy GAN trains and a plot compares generated and real samples."
      - description: "Plan for DCGAN and the creative challenge"
        one: "No plan for the remaining stages."
        two: "The plan names the DCGAN, but not which creative option you will build."
        three: "The plan names the DCGAN steps and the creative option with its data."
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
    - weight: 5
      description: "Stage 1.1: 1D Gaussian mixture dataset"
      preemerging: "Your submission gives the 1D Gaussian mixture data only in part, and it is missing its modes and a plot of the real distribution."
      beginning: "Your submission gives the 1D Gaussian mixture data, but it is unclear or incorrect on its modes and a plot of the real distribution."
      progressing: "Your submission gives the 1D Gaussian mixture data with its modes and a plot of the real distribution, with one small gap."
      proficient: "Your submission gives the 1D Gaussian mixture data with its modes and a plot of the real distribution, and you say why you chose it."
    - weight: 8
      description: "Stage 1.2: generator and discriminator definitions"
      preemerging: "Your code for the fully connected generator and discriminator is incomplete or does not run."
      beginning: "Your code for the fully connected generator and discriminator runs but gives wrong results when checked against a forward pass with the right input and output shapes, or you hardcoded the answer."
      progressing: "Your code for the fully connected generator and discriminator runs and gives correct results when checked against a forward pass with the right input and output shapes, with one small defect or missing check."
      proficient: "Your code for the fully connected generator and discriminator runs and gives correct results when checked against a forward pass with the right input and output shapes, and your submission shows how you verified it."
    - weight: 10
      description: "Stage 1.3: adversarial training loop and the generator's distribution over training"
      preemerging: "Your figure for the generator's output distribution against the real data at several points in training is missing, or has no axis labels or legend."
      beginning: "Your figure for the generator's output distribution against the real data at several points in training is labeled but does not show movement from noise toward the bimodal target."
      progressing: "Your figure for the generator's output distribution against the real data at several points in training is labeled and shows movement from noise toward the bimodal target, with one unclear part."
      proficient: "Your figure for the generator's output distribution against the real data at several points in training is labeled, shows movement from noise toward the bimodal target, and your written discussion refers to it."
    - weight: 10
      description: "Stage 2: DCGAN on MNIST for 10 to 20 epochs with samples saved every few epochs"
      preemerging: "Your figure for the saved generated digit grids over epochs is missing, or has no axis labels or legend."
      beginning: "Your figure for the saved generated digit grids over epochs is labeled but does not show visible improvement from noise to digits."
      progressing: "Your figure for the saved generated digit grids over epochs is labeled and shows visible improvement from noise to digits, with one unclear part."
      proficient: "Your figure for the saved generated digit grids over epochs is labeled, shows visible improvement from noise to digits, and your written discussion refers to it."
    - weight: 8
      description: "Stage 3: creative challenge data representation"
      preemerging: "Your submission gives the chosen option's dataset (2D shapes, 1D waveforms, or your own) only in part, and it is missing how the data is generated and represented."
      beginning: "Your submission gives the chosen option's dataset (2D shapes, 1D waveforms, or your own), but it is unclear or incorrect on how the data is generated and represented."
      progressing: "Your submission gives the chosen option's dataset (2D shapes, 1D waveforms, or your own) with how the data is generated and represented, with one small gap."
      proficient: "Your submission gives the chosen option's dataset (2D shapes, 1D waveforms, or your own) with how the data is generated and represented, and you say why you chose it."
    - weight: 10
      description: "Stage 3: generator and discriminator architecture and training for the chosen option"
      preemerging: "Your code for the architecture, objective and hyperparameters for your option is incomplete or does not run."
      beginning: "Your code for the architecture, objective and hyperparameters for your option runs but gives wrong results when checked against a trained model with real versus generated samples shown, or you hardcoded the answer."
      progressing: "Your code for the architecture, objective and hyperparameters for your option runs and gives correct results when checked against a trained model with real versus generated samples shown, with one small defect or missing check."
      proficient: "Your code for the architecture, objective and hyperparameters for your option runs and gives correct results when checked against a trained model with real versus generated samples shown, and your submission shows how you verified it."
    - weight: 6
      description: "Stage 3: diversity or multimodal evaluation of the generator"
      preemerging: "Your discussion of your discussion of the diversity analysis (mode count, variety, or whether multiple modes are captured) is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the diversity analysis (mode count, variety, or whether multiple modes are captured) describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the diversity analysis (mode count, variety, or whether multiple modes are captured) cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the diversity analysis (mode count, variety, or whether multiple modes are captured) cites specific results, explains the cause, and says what you would change or test next."
    - weight: 6
      description: "Discussion: adversarial loss curves, convergence behavior and artifacts"
      preemerging: "Your figure for the generator and discriminator loss curves is missing, or has no axis labels or legend."
      beginning: "Your figure for the generator and discriminator loss curves is labeled but does not show convergence behavior, with artifacts you observed in the samples."
      progressing: "Your figure for the generator and discriminator loss curves is labeled and shows convergence behavior, with artifacts you observed in the samples, with one unclear part."
      proficient: "Your figure for the generator and discriminator loss curves is labeled, shows convergence behavior, with artifacts you observed in the samples, and your written discussion refers to it."
    - weight: 5
      description: "Reflection: stability and mode collapse, and how you mitigated them"
      preemerging: "Your discussion of your discussion of the reflection on instability or mode collapse and the changes you tried is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the reflection on instability or mode collapse and the changes you tried describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the reflection on instability or mode collapse and the changes you tried cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the reflection on instability or mode collapse and the changes you tried cites specific results, explains the cause, and says what you would change or test next."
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
      proficient: "Every item in What to Turn In is present, opens, and is complete: the notebook (from-scratch GAN, DCGAN, and the creative challenge), the generated sample plots across epochs, the loss curve discussion, and the stability reflection."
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
      progressing: "The names the assignment specifies are followed (for example G, D, Generator, Discriminator), and any other names are clear and use one convention throughout, with one exception."
      proficient: "The names the assignment specifies are followed (for example G, D, Generator, Discriminator), and any other names are clear and use one convention throughout. No particular convention is required."
    - weight: 10
      description: "Use of first-draft feedback"
      preemerging: "No sign that the first-draft feedback was read, and the revision does not mention it."
      beginning: "The feedback is mentioned, but the revision changes little."
      progressing: "The revision changes things in response to the feedback, and a short note says what changed and why."
      proficient: "The revision responds to the feedback throughout, and a short reflection says what changed, what did not, and why."
tags:
  - deep-learning
  - generative-models
  - adversarial-learning
  - neural-networks
---

# Overview

Generative Adversarial Networks (GANs) train two models — a **generator** $G$ and a **discriminator** $D$ — in a minimax game:
$$
\min_G \max_D V(D,G) = \mathbb{E}_{x\sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z\sim p_z}[\log(1 - D(G(z)))].
$$
The generator learns to produce samples that fool the discriminator, while the discriminator learns to distinguish real from fake.

---

## Stage 0 — Setup

Use PyTorch (preferred) or TensorFlow.

```python
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
torch.manual_seed(0)
```

---

## Stage 1 — GAN from Scratch on a Toy Dataset

We create a **1D Gaussian mixture** dataset and train a small fully-connected GAN to approximate it.

### 1.1 Data

```python
# Mixture of Gaussians
n = 1000
x_real = np.concatenate([np.random.normal(-2, 0.3, n//2),
                         np.random.normal(2, 0.3, n//2)])
x_real = x_real.reshape(-1, 1).astype(np.float32)
real_data = torch.tensor(x_real)
loader = DataLoader(TensorDataset(real_data), batch_size=64, shuffle=True)

def plot_samples(samples, title="Samples"):
    plt.hist(samples.detach().numpy(), bins=50, alpha=0.7)
    plt.title(title); plt.show()
```

### 1.2 Model Definitions

```python
class Generator(nn.Module):
    def __init__(self, z_dim=1, hidden=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )
    def forward(self, z): return self.net(z)

class Discriminator(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid()
        )
    def forward(self, x): return self.net(x)
```

### 1.3 Training Loop

```python
z_dim = 1
G, D = Generator(z_dim), Discriminator()
opt_G = optim.Adam(G.parameters(), lr=1e-3)
opt_D = optim.Adam(D.parameters(), lr=1e-3)
criterion = nn.BCELoss()

for epoch in range(2000):
    for (x_batch,) in loader:
        bs = x_batch.size(0)
        # Real and fake labels
        y_real = torch.ones(bs, 1)
        y_fake = torch.zeros(bs, 1)
        # Train Discriminator
        z = torch.randn(bs, z_dim)
        x_fake = G(z).detach()
        D_loss = criterion(D(x_batch), y_real) + criterion(D(x_fake), y_fake)
        opt_D.zero_grad(); D_loss.backward(); opt_D.step()
        # Train Generator
        z = torch.randn(bs, z_dim)
        x_fake = G(z)
        G_loss = criterion(D(x_fake), y_real)
        opt_G.zero_grad(); G_loss.backward(); opt_G.step()
    if epoch % 500 == 0:
        print(f"Epoch {epoch}: D_loss={D_loss.item():.3f}, G_loss={G_loss.item():.3f}")
        z = torch.randn(500, z_dim)
        plot_samples(G(z).detach(), title=f"Epoch {epoch}")
```

**Checkpoint:** Observe how the generator distribution evolves from noise toward the bimodal data distribution.

---

## Stage 2 — Library GAN (DCGAN on MNIST)

Use PyTorch’s deep CNN-based GAN example to generate MNIST digits.

```python
from torchvision import datasets, transforms
from torchvision.utils import make_grid

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
loader = DataLoader(train_data, batch_size=128, shuffle=True)

# Define DCGAN generator and discriminator
class DCGenerator(nn.Module):
    def __init__(self, z_dim=100):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim, 64*4, 3, 1, 0, bias=False),
            nn.BatchNorm2d(64*4),
            nn.ReLU(True),
            nn.ConvTranspose2d(64*4, 64*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64*2),
            nn.ReLU(True),
            nn.ConvTranspose2d(64*2, 1, 4, 2, 1, bias=False),
            nn.Tanh()
        )
    def forward(self, z): return self.net(z)

class DCDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(128*7*7, 1),
            nn.Sigmoid()
        )
    def forward(self, x): return self.net(x)
```

Train this DCGAN for 10–20 epochs and visualize generated samples.

**Checkpoint:** Save generated images every few epochs to visualize improvement.

---

## Stage 3 — Scaffolded Creative Challenge: Domain-Specific GAN

Design and train a GAN for a **new creative purpose**. Choose one of the options below (or propose your own).

### Option A — 2D Shape Generator

Generate simple geometric shapes (circles, triangles, squares) as $$28\times28$$ binary images. Train a small GAN to reproduce the dataset distribution.

**Scaffold:**
```python
def make_shape_dataset(n=1000, size=28):
    imgs = np.zeros((n, size, size))
    for i in range(n):
        kind = np.random.choice(["circle", "square", "triangle"])
        if kind == "circle":
            rr, cc = np.ogrid[:size, :size]
            mask = (rr - size/2)**2 + (cc - size/2)**2 < (size/3)**2
        elif kind == "square":
            mask = np.zeros((size, size))
            mask[size//4:3*size//4, size//4:3*size//4] = 1
        else:  # triangle
            mask = np.tril(np.ones((size, size)))
        imgs[i][mask > 0.5] = 1
    return torch.tensor(imgs).unsqueeze(1).float()

shape_data = make_shape_dataset()
```

**Tasks:**
1. Implement generator and discriminator suitable for $$28\times28$$ grayscale images.
2. Train your GAN to reproduce the shape dataset.
3. Visualize real vs. generated samples.
4. Measure diversity (e.g., mode count, variety).

---

### Option B — Time-Series GAN (1D Synthetic Data)

Simulate 1D temporal patterns (e.g., sine waves, square waves, noise bursts) and train a GAN to model the temporal distribution.

```python
def make_wave_dataset(n=1000, T=100):
    X = []
    for _ in range(n):
        t = np.linspace(0, 1, T)
        mode = np.random.choice(["sine", "square", "noise"])
        if mode == "sine":
            x = np.sin(2*np.pi*(3+np.random.rand())*t)
        elif mode == "square":
            x = np.sign(np.sin(2*np.pi*(2+np.random.rand())*t))
        else:
            x = np.random.normal(0, 1, size=T)
        X.append(x)
    return torch.tensor(np.array(X)).float().unsqueeze(1)

waves = make_wave_dataset()
```

**Tasks:**
1. Use 1D convolutional GANs (Conv1d / ConvTranspose1d).
2. Visualize generated waveforms vs. real samples.
3. Analyze whether your generator captures multimodal behavior.

---

### Option C — (Design Your Own)

Propose a small dataset and domain (e.g., melodies, text embeddings, robot trajectories). Describe:
- The data representation.
- The generator/discriminator architecture.
- Your training objectives and hyperparameters.

---

## What to Turn In

1. A notebook implementing the **from-scratch GAN**, **library-based DCGAN**, and **creative challenge**.  
2. Generated sample plots (and optionally saved images) across epochs.  
3. Discussion: adversarial loss curves, convergence behavior, and observed artifacts.  
4. Reflections: how stability and mode collapse issues arose and how you mitigated them.  
5. Reproducibility: random seeds, hyperparameters, and code comments.
6. Submit everything as one ZIP file on the course Learning Management System (Canvas). Submit one ZIP per student.
7. Name files clearly and use the same naming convention throughout. This page requires no particular names.
8. Do not include downloaded datasets, model checkpoints, virtual environments, `__pycache__`, `.ipynb_checkpoints`, or OS and IDE files (`.DS_Store`, `.idea`, `.vscode`). If you submit a Git repository, add a `.gitignore` for them.

---
