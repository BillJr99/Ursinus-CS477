---
layout: textbook
permalink: /Tutorials/Gan
title: "CS477: A GAN From First Principles"

info:
  coursenum: CS477
  eyebrow: "Tutorial"
  numbering: false
  objectives:
    - "Compute the discriminator and generator losses by hand for one numeric example"
    - "Train a small GAN on a two-mode toy distribution and read mode coverage from its samples"
    - "Diagnose mode collapse and name one change that reduces it"

tags:
  - deep-learning
  - generative-models
---


## Learning Goals

This tutorial supports the [GAN class deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-gan.md) and the [GAN assignment](https://www.billmongan.com/Ursinus-CS477/Assignments/GAN). Work through it after class. By the end you can compute the two adversarial losses by hand, train a small GAN, and explain what its samples say about the target distribution.

The toy data here uses modes at **-3** and **+1**, deliberately different from the assignment's modes at -2 and +2.

## The Two Losses, By Hand

A discriminator sees real samples $$x$$ and generated samples $$G(z)$$. It is trained to output a high probability for real data and a low probability for fakes, using binary cross-entropy:

$$L_D = -\left[\log D(x) + \log(1 - D(G(z)))\right].$$

Take one real value with $$D(x)=0.9$$ and one fake with $$D(G(z))=0.3$$:

$$L_D = -\left[\log 0.9 + \log 0.7\right] = -\left[-0.1054 - 0.3567\right] = 0.4621.$$

The generator wants the discriminator to call its fakes real. The non-saturating loss is:

$$L_G = -\log D(G(z)) = -\log 0.3 = 1.2040.$$

When $$D(G(z))$$ is near 0, this loss is large but its gradient is also large, so the generator keeps learning. The saturating alternative $$\log(1-D(G(z)))$$ would give a tiny gradient there.

<details markdown="1">
<summary>Answers and checks</summary>

- $$L_D = 0.4621$$.
- $$L_G = 1.2040$$.
- If $$D(G(z))=0.05$$, then $$L_G = -\log 0.05 = 2.9957$$, larger again.

</details>

## The Same Idea in Code

The code trains on the two-mode target and prints how many generated samples land near each mode every 500 epochs.

```python
import torch, torch.nn as nn, torch.optim as optim, numpy as np
from torch.utils.data import DataLoader, TensorDataset
torch.manual_seed(0); np.random.seed(0)

n = 800
real = np.concatenate([np.random.normal(-3, 0.5, n//2),
                       np.random.normal(1, 0.5, n//2)]).reshape(-1, 1).astype(np.float32)
loader = DataLoader(TensorDataset(torch.tensor(real)), batch_size=64, shuffle=True)

class G(nn.Module):
    def __init__(self, z_dim=2, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(z_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    def forward(self, z):
        return self.net(z)

class D(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, hidden), nn.ReLU(), nn.Linear(hidden, 1), nn.Sigmoid())
    def forward(self, x):
        return self.net(x)

g, d = G(2), D()
og = optim.Adam(g.parameters(), lr=5e-4)
od = optim.Adam(d.parameters(), lr=5e-4)
crit = nn.BCELoss()

for epoch in range(1501):
    for (xb,) in loader:
        bs = xb.size(0)
        z = torch.randn(bs, 2)
        fake = g(z).detach()
        dl = crit(d(xb), torch.ones(bs, 1)) + crit(d(fake), torch.zeros(bs, 1))
        od.zero_grad(); dl.backward(); od.step()

        z = torch.randn(bs, 2)
        gl = crit(d(g(z)), torch.ones(bs, 1))
        og.zero_grad(); gl.backward(); og.step()
    if epoch in (0, 500, 1000, 1500):
        s = g(torch.randn(500, 2)).detach().numpy().ravel()
        print(f"epoch {epoch}: d_loss {dl.item():.3f} g_loss {gl.item():.3f}; "
              f"near -3: {np.mean(s < -1.0):.2f}, near +1: {np.mean(s > 0.0):.2f}")
```

Run it once. You should see something like:

```text
epoch 0: d_loss 1.435 g_loss 0.772; near -3: 0.00, near +1: 0.89
epoch 500: d_loss 1.374 g_loss 0.710; near -3: 0.51, near +1: 0.46
epoch 1000: d_loss 1.383 g_loss 0.721; near -3: 0.52, near +1: 0.46
epoch 1500: d_loss 1.387 g_loss 0.717; near -3: 0.52, near +1: 0.45
```

The generator starts near one region, then covers both modes. The discriminator loss stays near $$2\log 2 = 1.386$$ and the generator loss near $$\log 2 = 0.693$$. Those are the values for a discriminator that answers 0.5 every time, because it can no longer tell real from fake.

## Try a Small Change

Change the generator learning rate from `5e-4` to `2e-3` and run again. Write down what happens to the mode fractions and to the two losses.

<details markdown="1">
<summary>What to look for</summary>

A larger generator step often makes the losses oscillate, and the generator may spend long stretches near one mode before jumping. If you see one fraction near 0 for many epochs, that is mode collapse. Reducing the generator learning rate, or adding a second discriminator update per generator update, are two changes to try.

</details>

## Where This Goes

The [GAN assignment](https://www.billmongan.com/Ursinus-CS477/Assignments/GAN) uses the same loop with a neural generator and discriminator, then moves to a convolutional GAN on digit images. Keep your trained sample grids and loss curves: they are the evidence for the discussion rows of that rubric.
