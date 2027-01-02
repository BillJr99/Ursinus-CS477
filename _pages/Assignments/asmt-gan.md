---
layout: assignment
permalink: Assignments/GAN
title: "Assignment: Generative Adversarial Networks (GAN) - From Scratch and with Libraries"

info:
  points: 100
  goals:
    - Understand the adversarial training framework of GANs and their min-max objective.
    - Implement a simple GAN from scratch using PyTorch or TensorFlow for a 1D or 2D toy dataset.
    - Use a library-based GAN (DCGAN) on image data and evaluate generated samples.
    - Design and execute a creative GAN experiment for a novel dataset.
  purpose: "You build GANs from scratch and with a library, study how training succeeds or fails, and apply the idea to a creative data task."
  concepts:
    - Min-max optimization and adversarial dynamics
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
      - description: "Plan for the DCGAN (and the optional creative challenge)"
        one: "No plan for the remaining stages."
        two: "The plan names the DCGAN, but not the creative option you may try."
        three: "The plan names the DCGAN steps and the creative option with its data."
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
    - weight: 7
      description: "Stage 1.1: 1D Gaussian mixture dataset"
      preemerging: "The data is only partly given, with no modes or no plot of the real distribution."
      beginning: "The data is given, but its modes or the plot of the real distribution are unclear or wrong."
      progressing: "The data is given with its modes and a plot of the real distribution, with one small gap."
      proficient: "The data is given with its modes and a plot of the real distribution, and you say why you chose it."
    - weight: 11
      description: "Stage 1.2: generator and discriminator definitions"
      preemerging: "The fully connected generator or discriminator is incomplete or does not run."
      beginning: "Both run, but a forward pass gives the wrong input or output shapes, or the answer is hardcoded."
      progressing: "Both run and a forward pass gives the right shapes, with one small defect or missing check."
      proficient: "Both run, a forward pass gives the right input and output shapes, and your submission shows the check."
    - weight: 12
      description: "Stage 1.3: adversarial training loop and the generator's distribution over training"
      preemerging: "The figure of the generator's output against the real data at several points in training is missing, or has no axis labels or legend."
      beginning: "The figure is labeled, but it does not show movement from noise toward the bimodal target."
      progressing: "The figure is labeled and shows movement from noise toward the bimodal target, with one unclear part."
      proficient: "The figure is labeled, shows movement from noise toward the bimodal target, and your discussion refers to it."
    - weight: 16
      description: "Stage 2: DCGAN on MNIST for 10 to 20 epochs with samples saved every few epochs"
      preemerging: "The saved digit grids over epochs are missing, or have no labels."
      beginning: "The grids are labeled, but they show no visible improvement from noise to digits."
      progressing: "The grids are labeled and show visible improvement from noise to digits, with one unclear part."
      proficient: "The grids are labeled, show visible improvement from noise to digits, and your discussion refers to them."
    - weight: 10
      description: "Discussion: adversarial loss curves, convergence behavior and artifacts"
      preemerging: "The generator and discriminator loss curves are missing, or have no axis labels or legend."
      beginning: "The curves are labeled, but you do not discuss convergence or the artifacts you saw in the samples."
      progressing: "The curves are labeled, and you discuss convergence and the artifacts you saw, with one unclear part."
      proficient: "The curves are labeled, you discuss convergence and the artifacts you saw, and your discussion refers to the curves."
    - weight: 10
      description: "Reflection: stability and mode collapse, and how you mitigated them"
      preemerging: "A sentence or two on instability or mode collapse, with no evidence from your results."
      beginning: "The reflection describes your results but ties no plot, table or number to them."
      progressing: "The reflection cites numbers or plots, explains the cause, and names what you tried."
      proficient: "The reflection cites numbers or plots, explains the cause, names what you tried and what it changed, and says what you would try next."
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
      proficient: "One ZIP on Canvas, correct file types, and every link opens."
    - weight: 4
      description: "Documented"
      preemerging: "Almost no comments or notes, and a reader cannot tell how to run your work."
      beginning: "Some comments or notes, but a reader cannot tell what each stage does or how to run it."
      progressing: "Each function has a docstring or comment, each stage has a markdown note, and seeds, hyperparameters and library versions are listed, with one gap."
      proficient: "Each function has a docstring or comment, each stage has a markdown note, seeds, hyperparameters and library versions are listed, and a reader can run it from your notes alone."
    - weight: 3
      description: "All required files included"
      preemerging: "More than half of the items in What to Turn In are missing."
      beginning: "One or two required items are missing, empty, or will not open."
      progressing: "Every required item is present and opens, but one is incomplete."
      proficient: "Every item in What to Turn In is present, opens, and is complete: the notebook (from-scratch GAN and DCGAN), the generated sample plots across epochs, the loss curve discussion, and the stability reflection."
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
      preemerging: "Files and code have default or unclear names (Untitled.ipynb, final2.py, x1), and the class names the assignment gives are not used."
      beginning: "Some names are clear or follow the assignment, but others are generic, or the naming style is inconsistent."
      progressing: "The names the assignment gives are used (Generator, Discriminator, G, D), and other names are clear and consistent, with one exception."
      proficient: "The names the assignment gives are used (Generator, Discriminator, G, D), and other names are clear and use one convention throughout."
    - weight: 10
      description: "Use of first draft feedback"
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

## What to Do

**Workload:** about 9 hours (estimate; the toy GAN and the DCGAN on MNIST). The starter notebook [`GAN_Assignment_Starter.ipynb`](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/GAN_Assignment_Starter.ipynb) carries Stages 0-2 with the graded cells left as TODOs. The creative challenge is [optional practice]({{ site.baseurl }}/Assignments/GANCreativePractice), 0 points and no due date.

A GAN trains two networks against each other: a **generator** $$G$$ makes fake samples, and a **discriminator** $$D$$ tries to tell fake from real. They play a minimax game:

$$
\min_G \max_D V(D,G) = \mathbb{E}_{x\sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z\sim p_z}[\log(1 - D(G(z)))].
$$

You build one on a toy dataset, use a library DCGAN on images, then design your own experiment. Use PyTorch (preferred) or TensorFlow, and keep the seeds fixed.

### Stage 0: Set up

```python
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
torch.manual_seed(0)
```

### Stage 1: A GAN from scratch on a toy dataset

1. Make a 1D Gaussian mixture with two modes, and plot it.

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

{:start="2"}
2. Define a small fully connected generator and discriminator, and check that a forward pass gives the right shapes.

```python
class Generator(nn.Module):
    def __init__(self, z_dim=1, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1)
        )
    def forward(self, z): return self.net(z)

class Discriminator(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid()
        )
    def forward(self, x): return self.net(x)
```

{:start="3"}
3. Train them. Each step updates $$D$$ on real and fake batches, then updates $$G$$ to fool $$D$$. Plot the generator's samples every few hundred epochs, next to the real data.

```python
z_dim = 1
G, D = Generator(z_dim), Discriminator()
opt_G = optim.Adam(G.parameters(), lr=5e-4)
opt_D = optim.Adam(D.parameters(), lr=5e-4)
criterion = nn.BCELoss()

for epoch in range(3000):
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

**You should see:** real samples clustered around -2 and 2, and generated samples that start near the prior and move toward both modes. In the starter run the fractions within 1 of -2 and +2 reach 0.493 and 0.505 by epoch 2999 (seed 0).

**Checkpoint:** Run it twice with different seeds or learning rates. Does the generator reach both modes, or does it settle on one? If it settles on one, name that failure (mode collapse) and describe what you would change to recover the second mode.

### Stage 2: A library GAN (DCGAN on MNIST)

Train a DCGAN on MNIST for 10 to 20 epochs. Save a grid of generated digits every few epochs so you can see it improve. The starter notebook carries the training loop, the grid saving and the loss plot. The [GAN tutorial]({{ site.baseurl }}/Tutorials/Gan) works the same loop by hand on a toy dataset.

**You should see:** the generator output shape `(batch, 1, 28, 28)`, and grids that progress from noise to digit-like shapes. In the starter run the generated mean pixel moves from -0.537 at epoch 1 to -0.733 at epoch 10, against the real MNIST mean of -0.736.

```python
from torchvision import datasets, transforms
from torchvision.utils import make_grid

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
loader = DataLoader(train_data, batch_size=128, shuffle=True)

# Define DCGAN generator and discriminator for 28x28 output.
# The transposed convolutions map 1x1 -> 4x4 -> 7x7 -> 14x14 -> 28x28.
class DCGenerator(nn.Module):
    def __init__(self, z_dim=100):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim, 64, 4, 1, 0, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 3, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 16, 4, 2, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.ConvTranspose2d(16, 1, 4, 2, 1, bias=True),
            nn.Tanh()
        )
    def forward(self, z):
        return self.net(z.reshape(-1, z.shape[1], 1, 1))

class DCDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(16, 32, 4, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(64*3*3, 1)
        )
    def forward(self, x): return self.net(x)

G, D = DCGenerator(), DCDiscriminator()
check = G(torch.randn(8, 100))
assert tuple(check.shape) == (8, 1, 28, 28), check.shape
print("generator output:", tuple(check.shape), "discriminator output:", tuple(D(check).shape))
```

**Checkpoint:** Do your saved grids show the digits improving from noise?

### Stage 3: Creative challenge (optional practice)

The creative challenge is optional practice: 0 points and no due date. The full stage, with its dataset options,
starter code and its "you should see" line, is on the [GAN creative challenge practice page]({{ site.baseurl }}/Assignments/GANCreativePractice).

### Discuss and reflect

In your notebook, plot the generator and discriminator loss curves and describe what you see: convergence, artifacts in the samples, and any instability or mode collapse. Say what you tried to fix it and what changed.

### First draft

Submit a first draft by its due date, and use the feedback in your final draft. The draft needs the Stage 1 toy GAN running with a plot of generated against real samples, a plan for the DCGAN (and the optional creative challenge), and your questions.

## What to Turn In

Submit one ZIP per student on Canvas with:

1. A notebook with the from-scratch GAN and the DCGAN (the starter notebook with your graded cells filled in).
2. Generated sample plots (and optionally saved images) across epochs.
3. Your discussion of loss curves, convergence, artifacts, stability and mode collapse, citing a plot or number from your run.
4. Seeds, hyperparameters and code comments, so a reader can rerun your work.

Name files so they say whose work they are and which assignment, using the same convention as your other course files. Keep the class names `Generator` and `Discriminator`. Leave out downloaded datasets, model checkpoints, virtual environments, `__pycache__`, `.ipynb_checkpoints`, and OS and IDE files (`.DS_Store`, `.idea`, `.vscode`). If you submit a Git repository, add a `.gitignore` for them.

## How It Is Graded

The rubric has a row for each stage, then rows for the loss curve discussion, the stability reflection, on time, logistics, documentation, files, organization, naming and use of first-draft feedback. Discussion rows ask you to cite a plot or number from your own run.

## Self-Check

- [ ] The toy generator moves toward both modes, and your plots show it.
- [ ] The DCGAN grids improve across epochs.
- [ ] Every plot has labeled axes and a legend, and the notebook refers to it.
- [ ] The graded TODO cells are filled, and the notebook runs top to bottom.
- [ ] The ZIP holds only the required items.
