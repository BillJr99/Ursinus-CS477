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
      - description: "Plan for DCGAN and the creative challenge"
        one: "No plan for the remaining stages."
        two: "The plan names the DCGAN, but not which creative option you will build."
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
    - weight: 5
      description: "Stage 1.1: 1D Gaussian mixture dataset"
      preemerging: "The data is only partly given, with no modes or no plot of the real distribution."
      beginning: "The data is given, but its modes or the plot of the real distribution are unclear or wrong."
      progressing: "The data is given with its modes and a plot of the real distribution, with one small gap."
      proficient: "The data is given with its modes and a plot of the real distribution, and you say why you chose it."
    - weight: 8
      description: "Stage 1.2: generator and discriminator definitions"
      preemerging: "The fully connected generator or discriminator is incomplete or does not run."
      beginning: "Both run, but a forward pass gives the wrong input or output shapes, or the answer is hardcoded."
      progressing: "Both run and a forward pass gives the right shapes, with one small defect or missing check."
      proficient: "Both run, a forward pass gives the right input and output shapes, and your submission shows the check."
    - weight: 8
      description: "Stage 1.3: adversarial training loop and the generator's distribution over training"
      preemerging: "The figure of the generator's output against the real data at several points in training is missing, or has no axis labels or legend."
      beginning: "The figure is labeled, but it does not show movement from noise toward the bimodal target."
      progressing: "The figure is labeled and shows movement from noise toward the bimodal target, with one unclear part."
      proficient: "The figure is labeled, shows movement from noise toward the bimodal target, and your discussion refers to it."
    - weight: 10
      description: "Stage 2: DCGAN on MNIST for 10 to 20 epochs with samples saved every few epochs"
      preemerging: "The saved digit grids over epochs are missing, or have no labels."
      beginning: "The grids are labeled, but they show no visible improvement from noise to digits."
      progressing: "The grids are labeled and show visible improvement from noise to digits, with one unclear part."
      proficient: "The grids are labeled, show visible improvement from noise to digits, and your discussion refers to them."
    - weight: 8
      description: "Stage 3: creative challenge data representation"
      preemerging: "The dataset for your option (2D shapes, 1D waveforms, or your own) is only partly given, with no account of how it is generated and represented."
      beginning: "The dataset is given, but how it is generated or represented is unclear or wrong."
      progressing: "The dataset is given with how it is generated and represented, with one small gap."
      proficient: "The dataset is given with how it is generated and represented, and you say why you chose it."
    - weight: 10
      description: "Stage 3: generator and discriminator architecture and training for the chosen option"
      preemerging: "The architecture, objective or hyperparameters for your option are incomplete or do not run."
      beginning: "They run, but no trained model is shown with real and generated samples side by side, or the answer is hardcoded."
      progressing: "They run, and a trained model is shown with real and generated samples, with one small defect or missing check."
      proficient: "They run, a trained model is shown with real and generated samples, and your submission shows how you verified it."
    - weight: 6
      description: "Stage 3: diversity or multimodal evaluation of the generator"
      preemerging: "A sentence or two on diversity (mode count, variety, whether several modes are captured), with no evidence from your results."
      beginning: "The discussion describes your results but ties no plot, table or number to them."
      progressing: "The discussion cites numbers or plots from your run and explains the cause."
      proficient: "The discussion cites numbers or plots, explains the cause, and says what you would change or test next."
    - weight: 6
      description: "Discussion: adversarial loss curves, convergence behavior and artifacts"
      preemerging: "The generator and discriminator loss curves are missing, or have no axis labels or legend."
      beginning: "The curves are labeled, but you do not discuss convergence or the artifacts you saw in the samples."
      progressing: "The curves are labeled, and you discuss convergence and the artifacts you saw, with one unclear part."
      proficient: "The curves are labeled, you discuss convergence and the artifacts you saw, and your discussion refers to the curves."
    - weight: 5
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
      proficient: "Every item in What to Turn In is present, opens, and is complete: the notebook (from-scratch GAN, DCGAN, and the creative challenge), the generated sample plots across epochs, the loss curve discussion, and the stability reflection."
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

**Workload:** about 12 to 16 hours (estimate; toy GAN, DCGAN training on MNIST, and a creative dataset with its own model).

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

{:start="3"}
3. Train them. Each step updates $$D$$ on real and fake batches, then updates $$G$$ to fool $$D$$. Plot the generator's samples every few hundred epochs, next to the real data.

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

**You should see:** real samples clustered around -2 and 2, and generated samples that start near the prior and move as training proceeds.

**Checkpoint:** Run it twice with different seeds or learning rates. Does the generator reach both modes, or does it settle on one? If it settles on one, name that failure (mode collapse) and describe what you would change to recover the second mode.

### Stage 2: A library GAN (DCGAN on MNIST)

Train a DCGAN on MNIST for 10 to 20 epochs. Save a grid of generated digits every few epochs so you can see it improve. A working training loop, with real output at each stage, is in the [GAN tutorial](https://www.billmongan.com/Ursinus-CS477/Tutorials/Gan); use it as your reference implementation.

**You should see:** the generator output shape `(batch, 1, 28, 28)`, and grids that progress from noise to digit-like shapes.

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
            nn.ConvTranspose2d(z_dim, 256, 4, 1, 0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 3, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 1, 4, 2, 1, bias=False),
            nn.Tanh()
        )
    def forward(self, z):
        return self.net(z.reshape(-1, z.shape[1], 1, 1))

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

**Checkpoint:** Do your saved grids show the digits improving from noise?

### Stage 3: Creative challenge

Design and train a GAN for a new purpose. Pick one option, or propose your own. Whichever you pick:

1. Build or generate the dataset and explain how it is represented.
2. Write a generator and discriminator that fit your data, with your objective and hyperparameters.
3. Show real and generated samples side by side.
4. Measure diversity (for example, mode count or variety) and say what it shows.

**You should see:** for Option A, three shape types in the dataset and generated samples; for Option B, all three waveform modes represented if training succeeds.

**Option A: 2D shapes.** Generate circles, triangles and squares as $$28\times28$$ binary images, and train a small GAN on them.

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

**Option B: time series.** Simulate sine waves, square waves and noise bursts, and train a 1D convolutional GAN (`Conv1d` and `ConvTranspose1d`). Does your generator capture all the modes?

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

**Option C: your own.** Propose a small dataset (melodies, text embeddings, robot trajectories). Describe the data representation, the architecture, and your objectives and hyperparameters.

### Discuss and reflect

In your notebook, plot the generator and discriminator loss curves and describe what you see: convergence, artifacts in the samples, and any instability or mode collapse. Say what you tried to fix it and what changed.

### First draft

Submit a first draft by its due date, and use the feedback in your final draft. The draft needs the Stage 1 toy GAN running with a plot of generated against real samples, a plan for the DCGAN and your creative option, and your questions.

## What to Turn In

Submit one ZIP per student on Canvas with:

1. A notebook with the from-scratch GAN, the DCGAN and the creative challenge.
2. Generated sample plots (and optionally saved images) across epochs.
3. Your discussion of loss curves, convergence and artifacts.
4. Your reflection on stability and mode collapse, and how you mitigated them.
5. Seeds, hyperparameters and code comments, so a reader can rerun your work.

Name files so they say whose work they are and which assignment, using the same convention as your other course files. Keep the class names `Generator` and `Discriminator`. Leave out downloaded datasets, model checkpoints, virtual environments, `__pycache__`, `.ipynb_checkpoints`, and OS and IDE files (`.DS_Store`, `.idea`, `.vscode`). If you submit a Git repository, add a `.gitignore` for them.

## How It Is Graded

The rubric has a row for each stage, then rows for the loss curve discussion, the stability reflection, on time, logistics, documentation, files, organization, naming and use of first-draft feedback. Discussion rows ask you to cite a plot or number from your own run.

## Self-Check

- [ ] The toy generator moves toward both modes, and your plots show it.
- [ ] The DCGAN grids improve across epochs.
- [ ] Your creative option shows real and generated samples, and a diversity measure.
- [ ] Every plot has labeled axes and a legend, and the notebook refers to it.
- [ ] The notebook runs top to bottom, and the ZIP holds only the required items.
