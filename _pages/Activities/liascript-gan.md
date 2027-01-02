<!--
author:   William M. Mongan
language: en
narrator: US English Male
comment:  Render via https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-gan.md
import:   https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md
link:     https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-5
           https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap
-->

# Generative Adversarial Networks (GAN)

A GAN learns to make new data by pitting two networks against each other: a forger and a detective. They learn what good data looks like by competing.

**By the end of today you can:**

- Explain the generator and discriminator and what each one is trying to do
- Write the min-max objective and say what its optimum means
- Read a GAN training loop and say which update happens when
- Name the common failure modes (mode collapse, vanishing gradients, oscillation) and one remedy for each
- Choose a metric (IS, FID) to judge generated samples

**Roles:** Manager, Recorder, Presenter, Reflector. The Recorder keeps one running list of what the generator and discriminator each know.

**Today's plan:**

1. What generative modeling learns, and the two players in a GAN.
2. The min-max objective and its optimal discriminator.
3. Generator and discriminator architectures and the alternating updates.
4. Failure modes, remedies, and how to judge samples.

<details><summary>Speaker notes</summary>

So far we have predicted y from x. Today we model the data itself. The idea to hold on to is a game with two players, and the training is the game.

</details>

## Learning to Generate Data

Supervised learning learns $p(y\mid x)$ from labeled pairs. **Generative modeling** learns $p(x)$, the distribution of the data itself. Then we can sample new digits that look like MNIST, or new images and sounds.

A GAN trains two networks that compete:

- **Generator $G$:** turns random noise into data that looks real.
- **Discriminator $D$:** tells real data from generated data.

At the ideal end of training, $p_G(x) = p_{data}(x)$, and $D$ can only guess.

**Discuss:** Why might a forger and a detective improve each other?

**Do:** Open the [GAN on MNIST notebook](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/GAN_MNIST.ipynb) and run the first cells to see the generator's samples before any training.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/GAN_MNIST.ipynb)

<details><summary>Speaker notes</summary>

Let teams offer their own comparisons before you offer one. Ask what feedback each player gets and what each player never sees. Give the notebook a few minutes and ask what the untrained samples look like.

</details>

## The Min-Max Game

The **value function** is

$$
V(G, D) = \mathbb{E}_{x \sim p_{data}(x)} [\log D(x)] + \mathbb{E}_{z \sim p_z(z)} [\log (1 - D(G(z)))]
$$

and training solves

$$
\min_G \max_D V(G, D).
$$

- $p_z$ is a simple latent prior, such as uniform or Gaussian.
- $G(z)$ maps latent noise to data space.
- $D(x)$ is the probability that $x$ is real.

**Discuss:** What does $D$ want each of the two terms to do? What does $G$ want?

**Do:** If $D$ is fooled completely and always outputs 0.5, what is $V$? (Hint: $\log 0.5 + \log 0.5$.)

<details><summary>Speaker notes</summary>

Have students point at each term in the formula and say whose job it is. For the numeric question, give them time with the hint and ask to see the arithmetic. Common slip: dropping the log or mixing bases. The next slide ties the result to a constant.

</details>

## The Optimal Discriminator

For a fixed $G$, the best discriminator has a closed form:

$$
D^*(x) = \frac{p_{data}(x)}{p_{data}(x) + p_G(x)}.
$$

Put $D^*$ back into $V$ and we get

$$
C(G) = V(G, D^*) = -\log(4) + 2 \cdot \text{JSD}(p_{data} \parallel p_G),
$$

where **JSD** is the Jensen-Shannon divergence. The generator's best case is to drive that divergence to zero, so minimizing it drives $p_G \to p_{data}$.

**Discuss:** What is $D^*(x)$ when $p_G = p_{data}$?

**Do:** Check your answer against the value of $V$ from the last slide.

<details><summary>Speaker notes</summary>

Ask for the value before students look back at the previous slide, then have them check against it. If answers disagree, ask each person to substitute into the formula. At that point ask what there is left for the discriminator to learn.

</details>

## Training Objective Variants

The original generator loss $\log(1 - D(G(z)))$ gives vanishing gradients early on, when $D$ easily spots fakes. In practice we train $G$ to **maximize** $\log D(G(z))$ instead (the non-saturating trick).

Other formulations:

- **Least-Squares GAN:** the loss $(D(x) - y)^2$ for stability.
- **Wasserstein GAN (WGAN):** replaces JSD with Earth Mover distance for smoother gradients.
- **WGAN-GP:** adds a gradient penalty to enforce Lipschitz continuity.

**Discuss:** Why is a gradient near zero a problem for a generator that is losing?

**Do:** Write both generator losses side by side and say which one gives a larger gradient when $D(G(z))$ is near 0.

<details><summary>Speaker notes</summary>

Ask students to sketch both loss curves as a function of D(G(z)) before they answer. Circulate during the writing task and check that both losses are written correctly. Listen for students who confuse maximizing with minimizing; have them say the direction aloud.

</details>

## The Generator

The generator maps a random vector $z \in \mathbb{R}^d$ to image space. Image generators usually use transposed convolutions and batch normalization. This small version uses fully connected layers with ReLU and a tanh output:

```python
import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, z_dim=100, img_dim=784):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(z_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, img_dim),
            nn.Tanh()
        )
    def forward(self, z):
        return self.model(z)
```

**Discuss:** Why does the last layer use `Tanh`?

**Do:** What shape goes in, and what shape comes out, for `z_dim=100` and `img_dim=784`?

<details><summary>Speaker notes</summary>

Ask for the output range before you reveal the reason, and ask what has to match it elsewhere in the code. For the shapes, have students trace them through the layers, line by line, instead of guessing.

</details>

## The Discriminator

The discriminator is a binary classifier: real or fake.

```python
class Discriminator(nn.Module):
    def __init__(self, img_dim=784):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(img_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.model(x)
```

**Discuss:** Why use `LeakyReLU` here instead of `ReLU`?

**Do:** Count the layers. What does the final `Sigmoid` turn the output into?

<details><summary>Speaker notes</summary>

Let students compare the two activations in their own words, and ask what each does to a negative input. For the count, check that everyone includes the same layers. Then ask what the last layer is for and what loss it pairs with.

</details>

## Alternating Updates

Each step has four parts:

1. Sample a minibatch of real data $x \sim p_{data}(x)$.
2. Sample latent noise $z \sim p_z(z)$.
3. Update the discriminator: $L_D = -[\log D(x) + \log (1 - D(G(z)))]$
4. Update the generator: $L_G = -\log D(G(z))$

We usually alternate one $D$ update with one $G$ update.

**Discuss:** Why do we `detach()` the fake images when training the discriminator?

**Do:** Find the discriminator update and the generator update in the loop on the next slide.

<details><summary>Speaker notes</summary>

Ask students to say what each network's parameters are during each step before they answer. If they struggle, have them trace which tensors carry gradients into which optimizer. Use the Do task to preview the next slide's loop.

</details>

## The Training Loop

```python
import torch.optim as optim

z_dim = 100
device = "cuda" if torch.cuda.is_available() else "cpu"
gen, disc = Generator(z_dim).to(device), Discriminator().to(device)
criterion = nn.BCELoss()
g_opt = optim.Adam(gen.parameters(), lr=2e-4, betas=(0.5, 0.999))
d_opt = optim.Adam(disc.parameters(), lr=2e-4, betas=(0.5, 0.999))

for epoch in range(num_epochs):
    for real, _ in dataloader:
        real = real.view(-1, 784).to(device)
        batch_size = real.size(0)

        # Train Discriminator
        z = torch.randn(batch_size, z_dim).to(device)
        fake = gen(z)
        d_loss = criterion(disc(real), torch.ones_like(disc(real))) +                  criterion(disc(fake.detach()), torch.zeros_like(disc(fake)))
        d_opt.zero_grad(); d_loss.backward(); d_opt.step()

        # Train Generator
        z = torch.randn(batch_size, z_dim).to(device)
        fake = gen(z)
        g_loss = criterion(disc(fake), torch.ones_like(disc(fake)))
        g_opt.zero_grad(); g_loss.backward(); g_opt.step()
```

**Discuss:** In the generator update, the target is `ones_like`. Why do we label fakes as real here?

**Do:** In the notebook, run a few epochs and plot the generator and discriminator losses.

<details><summary>Speaker notes</summary>

Give teams a minute with the labeling question and ask for a one-sentence reason. When they run the epochs, ask what they expect the two loss curves to do before they plot them, and compare afterward.

</details>

## When Training Goes Wrong

| Problem | What you see | Remedies |
|---|---|---|
| **Mode collapse** | The generator produces limited variety | Minibatch discrimination, feature matching |
| **Vanishing gradients** | $D$ is too strong early on | Non-saturating loss, label smoothing |
| **Oscillation** | The adversarial losses never settle | WGAN-GP, two-time-scale update rule (TTUR) |

**Discuss:** All of your generated digits look like the same "1". Which problem is that?

**Do:** Pick the remedy you would try first, and say what you would change in the loop.

<details><summary>Speaker notes</summary>

Have teams name the symptom before the label. For the remedy, ask each team to name one change to the loop and what they would watch to see whether it worked. Which remedy works depends on the data, so accept more than one answer if the reasoning holds.

</details>

## Evaluating a GAN

**Quantitative:**

- **Inception Score (IS):** realism and diversity.
- **Fréchet Inception Distance (FID):** distance between the feature statistics of real and generated data.
- **Precision and recall for generative models:** separates fidelity from coverage.

**Qualitative:** look at samples over epochs, and interpolate in latent space to check that it is smooth.

**Discuss:** Why is the loss curve not a good measure of sample quality in a GAN?

**Do:** In the notebook, interpolate between two latent vectors and describe the images in between.

<details><summary>Speaker notes</summary>

Ask for predictions about the loss curves before showing them. In the interpolation task, ask students to describe what changes smoothly and what does not. Ask what they would measure instead of the loss curve, and accept several answers.

</details>

## Applications and Check

- **Conditional GANs (cGAN):** condition on class labels or attributes.
- **CycleGAN:** unpaired image-to-image translation.
- **StyleGAN:** progressive growing, adaptive instance normalization.
- **Diffusion models:** a modern successor that uses denoising score matching.

Which of the following best describes the goal of the generator in a GAN?

[(X)] Produce samples that the discriminator classifies as real.
[( )] Estimate the posterior $p(y \mid x)$.
[( )] Directly compute the likelihood $p(x)$.

## Check: The Game and the Loop

A working toy GAN with printed mode coverage: [the GAN tutorial](https://www.billmongan.com/Ursinus-CS477/Tutorials/Gan).

When $D(x)=0.5$ everywhere, the value $V(G,D)$ is:

[( )] 0
[(X)] $\log(0.5)+\log(0.5)$
[( )] $\log 4$
[( )] $-\log(0.5)$

At the optimum with $p_G=p_{data}$, the discriminator outputs:

[( )] 0 for fakes and 1 for reals
[(X)] 0.5 everywhere
[( )] random noise
[( )] 1 everywhere

In the training loop, the generator update labels its fake samples as:

[( )] fake (0)
[(X)] real (1)
[( )] half-real (0.5)
[( )] the predicted class

<details><summary>Speaker notes</summary>

The first answer connects to the constant $-\log 4$; the second is the equilibrium; the third is the non-saturating trick in code.

</details>

**Exercises:**

1. Modify the latent dimension `z_dim` and observe its effect on diversity.
2. Replace fully connected layers with convolutional ones (DCGAN).
3. Compare training with BCE loss and the least-squares GAN loss.
4. Plot generator and discriminator losses per epoch to detect instability.

**You've succeeded when:** you can point to a plot or a number from your run that shows the change you predicted.

**Do:** Choose one exercise and run it in the notebook before next class.

<details><summary>Speaker notes</summary>

If you remember one thing: the generator never sees the data directly. It learns only from how the discriminator reacts.

</details>

## Reflection

- **Personal:** Have you ever been fooled by something that looked real? What did you check?
- **Technical:** What evidence would convince you that a generator has really learned the data distribution?
- **Societal:** What harm follows when generated media cannot be told apart from recorded media?
