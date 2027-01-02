---
layout: textbook
permalink: Assignments/GANCreativePractice
title: "CS477: GAN Creative Challenge (Optional Practice)"

info:
  purpose: "To design and train a GAN for a dataset you choose, and to read its samples and mode coverage with evidence."
  goals:
    - Build or generate a small dataset and say how it is represented.
    - Write a generator and discriminator that fit your data.
    - Show real and generated samples side by side.
    - Measure diversity and explain what it shows.

tags:
  - deep-learning
  - generative-models
  - adversarial-learning
  - optional-practice
---

> **Optional practice.** This page is optional: it is not graded and not handed in. It carries the creative
> challenge from the GAN assignment so the topic stays in the course. Work it after Stages 1 and 2 of the
> assignment and the [GAN class deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-gan.md).
> The starter notebook [`GAN_Assignment_Starter.ipynb`](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/GAN_Assignment_Starter.ipynb)
> has the toy GAN and the DCGAN loop you can copy from.

## What to Do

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

## Try This

1. Plot real and generated samples side by side and describe the differences.
2. Count the modes your generator covers and compare it with the real data.
3. Change the learning rate or the balance of discriminator and generator updates, and record what changes.
4. Write one paragraph on what your run shows about mode collapse and stability.
