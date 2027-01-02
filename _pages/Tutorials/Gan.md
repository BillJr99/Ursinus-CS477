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
    - "Train a small GAN on two 2D blobs and read mode coverage from its samples"
    - "Diagnose mode collapse and name one change that reduces it"

tags:
  - deep-learning
  - generative-models
---


## Learning Goals

This tutorial supports the [GAN class deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-gan.md) and the [GAN assignment]({{ site.baseurl }}/Assignments/GAN). Work through it after class. By the end you can compute the two adversarial losses by hand, train a small GAN, and explain what its samples say about the target distribution.

The toy data here is two 2D Gaussian blobs at **(-2,-1)** and **(1,2)** with a 0.4 spread, deliberately different from the assignment's one-dimensional mixture at -2 and +2.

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

The code trains on the two-blob target and prints how many generated samples land in each blob region every 500 epochs.

```python
import torch, torch.nn as nn, torch.optim as optim, numpy as np
from torch.utils.data import DataLoader, TensorDataset
torch.manual_seed(2); np.random.seed(2)

n = 800
a = np.random.normal([-2., -1.], 0.4, (n // 2, 2))
b = np.random.normal([1., 2.], 0.4, (n // 2, 2))
real = np.concatenate([a, b]).astype(np.float32)
loader = DataLoader(TensorDataset(torch.tensor(real)), batch_size=64, shuffle=True)

class G(nn.Module):
    def __init__(self, z_dim=2, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(z_dim, hidden), nn.Tanh(), nn.Linear(hidden, 2))
    def forward(self, z):
        return self.net(z)

class D(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, 1), nn.Sigmoid())
    def forward(self, x):
        return self.net(x)

g, d = G(), D()
og = optim.Adam(g.parameters(), lr=5e-4)
od = optim.Adam(d.parameters(), lr=5e-4)
crit = nn.BCELoss()

for epoch in range(2001):
    for (xb,) in loader:
        bs = xb.size(0)
        z = torch.randn(bs, 2)
        fake = g(z).detach()
        dl = crit(d(xb), torch.ones(bs, 1)) + crit(d(fake), torch.zeros(bs, 1))
        od.zero_grad(); dl.backward(); od.step()

        z = torch.randn(bs, 2)
        gl = crit(d(g(z)), torch.ones(bs, 1))
        og.zero_grad(); gl.backward(); og.step()
    if epoch in (0, 500, 1000, 2000):
        s = g(torch.randn(500, 2)).detach().numpy()
        f1 = np.mean((s[:, 0] < -0.5) & (s[:, 1] < 0.5))
        f2 = np.mean((s[:, 0] > 0.5) & (s[:, 1] > 0.5))
        print(f"epoch {epoch}: d_loss {dl.item():.3f} g_loss {gl.item():.3f}; "
              f"blob A {f1:.2f} blob B {f2:.2f}")
```

Run it once. You should see something like:

```text
epoch 0: d_loss 1.494 g_loss 0.857; blob A 0.00 blob B 0.00
epoch 500: d_loss 1.352 g_loss 0.681; blob A 0.48 blob B 0.45
epoch 1000: d_loss 1.384 g_loss 0.703; blob A 0.41 blob B 0.55
epoch 2000: d_loss 1.388 g_loss 0.712; blob A 0.46 blob B 0.48
```

The generator starts outside both blobs, then covers them about equally. The discriminator loss stays near $$2\log 2 = 1.386$$ and the generator loss near $$\log 2 = 0.693$$. Those are the values for a discriminator that answers 0.5 every time, because it can no longer tell real from fake.

## Try a Small Change

Change the generator learning rate from `5e-4` to `2e-3` and run again. Write down what happens to the mode fractions and to the two losses.

<details markdown="1">
<summary>What to look for</summary>

A larger generator step often makes the losses oscillate, and the generator may spend long stretches near one mode before jumping. If you see one fraction near 0 for many epochs, that is mode collapse. Reducing the generator learning rate, or adding a second discriminator update per generator update, are two changes to try.

</details>

## Where This Goes

The [GAN assignment]({{ site.baseurl }}/Assignments/GAN) uses the same loop with a neural generator and discriminator, then moves to a convolutional GAN on digit images. Keep your trained sample grids and loss curves: they are the evidence for the discussion rows of that rubric.
