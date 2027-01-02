---
layout: textbook
permalink: /Tutorials/CnnRnn
title: "CS477: One Convolution and One Recurrent Step"

info:
  coursenum: CS477
  eyebrow: "Tutorial"
  numbering: false
  objectives:
    - "Compute one 3x3 convolution with a smoothing filter by hand"
    - "Compute three steps of a scalar RNN recurrence by hand"
    - "Reproduce both in code and describe what each operation preserves"

tags:
  - deep-learning
  - convolutional-networks
  - recurrent-networks
---


## Learning Goals

This tutorial supports the [CNN and RNN class deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-cnnrnn.md) and the [CNN-RNN assignment](https://www.billmongan.com/Ursinus-CS477/Assignments/CNN_RNN). Work through it after class. By the end you can do one convolution and one recurrent update by hand, then reproduce them in code.

## A Convolution, By Hand

Start with this $$5\times 5$$ image and a $$3\times 3$$ smoothing filter whose entries are all $$1/9$$:

$$
I=\begin{bmatrix}
1&2&1&0&0\\
1&2&1&0&0\\
1&2&1&0&0\\
0&0&0&1&2\\
0&0&0&1&2
\end{bmatrix},\qquad
K=\frac19\begin{bmatrix}1&1&1\\1&1&1\\1&1&1\end{bmatrix}.
$$

With stride 1 and no padding, the output is $$3\times 3$$. The top-left entry averages the top-left $$3\times 3$$ patch:

$$S_{00}=\frac{1+2+1+1+2+1+1+2+1}{9}=\frac{12}{9}=1.3333.$$

The bottom-right entry averages rows 2 to 4 and columns 2 to 4:

$$S_{22}=\frac{1+0+0+0+1+2+0+1+2}{9}=\frac{7}{9}=0.7778.$$

<details markdown="1">
<summary>Check yourself</summary>

- The output is smaller than the input because the filter has to fit inside it.
- With padding 1 the output would stay $$5\times 5$$.
- Averaging blurs edges: the jump from 2 to 0 in the image becomes a gradual fall in the output.

</details>

## The Same Convolution in Code

```python
import numpy as np

I = np.array([[1., 2., 1., 0., 0.],
              [1., 2., 1., 0., 0.],
              [1., 2., 1., 0., 0.],
              [0., 0., 0., 1., 2.],
              [0., 0., 0., 1., 2.]])
K = np.ones((3, 3)) / 9.0
out = np.zeros((3, 3))
for i in range(3):
    for j in range(3):
        out[i, j] = np.sum(I[i:i+3, j:j+3] * K)

print(np.round(out, 4))
print("out[0,0] =", round(out[0, 0], 4), " out[2,2] =", round(out[2, 2], 4))
```

Run it once. You should see:

```text
[[1.3333 1.     0.3333]
 [0.8889 0.7778 0.5556]
 [0.4444 0.5556 0.7778]]
out[0,0] = 1.3333  out[2,2] = 0.7778
```

## One Recurrent Step, By Hand

A simple recurrent update is $$h_t = \tanh(0.5\,x_t + 0.8\,h_{t-1})$$, starting from $$h_0=0$$, with inputs $$x = [1,-1,1,-1,1]$$.

$$
h_1=\tanh(0.5)=0.4621,\quad
h_2=\tanh(-0.5+0.8\cdot 0.4621)=\tanh(-0.1303)=-0.1296,
$$
$$
h_3=\tanh(0.5+0.8\cdot(-0.1296))=\tanh(0.3963)=0.3768.
$$

Each new state mixes the current input with a discounted version of everything before it. That discount is why long-range dependencies fade.

## The Same Recurrence in Code

```python
import numpy as np

h = 0.0
xs = [1., -1., 1., -1., 1.]
hs = []
for x in xs:
    h = np.tanh(0.5 * x + 0.8 * h)
    hs.append(h)
print("hidden trace:", np.round(hs, 4))
```

Run it once. You should see:

```text
hidden trace: [ 0.4621 -0.1296  0.3768 -0.196   0.3303]
```

## Try a Small Change

Change the recurrent weight from `0.8` to `0.99` and run again. What happens to the hidden values over time, and what does that suggest about vanishing gradients?

<details markdown="1">
<summary>What to look for</summary>

Each state carries over more of the one before it: $$h_2$$ is $$-0.0425$$ instead of $$-0.1296$$, because more of the positive $$h_1$$ remains. When many such factors multiply along a sequence, their product can shrink toward zero or grow without bound, which is the vanishing and exploding gradient problem behind LSTM gates.

</details>

## Where This Goes

The [CNN-RNN assignment](https://www.billmongan.com/Ursinus-CS477/Assignments/CNN_RNN) asks you to write a convolution layer and an RNN cell from scratch, then combine them on moving-dot sequences. Keep this page's hand computations next to your checks.
