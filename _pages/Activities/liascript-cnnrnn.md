<!--
author:   William M. Mongan
language: en
narrator: US English Male
comment:  Render via https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-cnnrnn.md
import:   https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md
link:     https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-5
           https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap
-->

# Convolutional and Recurrent Neural Networks

CNNs find patterns in space, and RNNs carry memory through time. Both reuse the same weights again and again: a filter slides across an image, and a hidden state slides across a sequence.

**By the end of today you can:**

- Say what a receptive field and a filter are, and why weight sharing cuts the parameter count
- Compute one small convolution by hand and check it in code
- Name the layers of a CNN and what each one does to a tensor
- Write one RNN update by hand and explain what the hidden state remembers
- Explain why long sequences make gradients vanish, and what gates do about it
- Describe one way to put a CNN and an RNN together

<details><summary>Speaker notes</summary>

The two ideas look different but share a trick: reuse the same weights at every position. A CNN reuses a filter across space; an RNN reuses its transition weights across time. Keep that parallel in front of the room.

</details>

## How Today Runs

Hand-checked convolution and recurrent steps with real output: [the CNN-RNN tutorial](https://www.billmongan.com/Ursinus-CS477/Tutorials/CnnRnn).

| Part | What your team does |
|---|---|
| Convolution | Compute one filter on a tiny image by hand, then in code |
| CNN layers | Trace a tensor through Conv2d, ReLU, pooling and flatten |
| RNN | Write one update, then unroll it and look at the gradient |
| Gates | Read the LSTM equations and say what each gate decides |
| Hybrid | Say where a CNN and an RNN each belong in one model |

The longer self-paced treatment of these ideas, with more code, is in [the neural networks practice, part 3](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-neuralnets-practice-3.md).

**Do:** Move to your team and rotate roles (Manager, Recorder, Presenter, Reflector). The Recorder keeps one running list of "what each architecture can and cannot see."

<details><summary>Speaker notes</summary>

The failure list matters more than the equations. A CNN cannot see order; an RNN cannot see a whole image at once. The hybrid exists because each covers the other's blind spot.

</details>

## Convolution: The Idea

A fully connected layer connects every input to every neuron. For an image that is wasteful: it ignores that neighboring pixels belong together, and the weight count explodes.

A **convolutional layer** uses two ideas:

1. **Local connectivity.** Each neuron looks at a small window of the image, its **receptive field**.
2. **Weight sharing.** The same small grid of weights, the **filter** or **kernel**, is slid across every position.

The output of one filter is a **feature map**: a new image that lights up where the pattern appears.

**Discuss:** What does a filter that detects a vertical edge do to a picture of a horizon?

**Do:** With your team, sketch a 4 by 4 image and a 2 by 2 filter, and compute the first entry of the feature map by hand.

<details><summary>Speaker notes</summary>

Watch for teams that multiply the filter by the image patch and forget to sum. The sum is the whole point: one number per position.

</details>

## One Convolution, By Hand and in Code

A convolution sums the elementwise product of the filter and the patch under it. For a 3 by 3 image and a 2 by 2 filter, the feature map is 2 by 2:

<!-- run: id=cs477-liascript-cnnrnn-1 -->
```python
import numpy as np

image = np.array([[1, 2, 3],
                  [4, 5, 6],
                  [7, 8, 9]], dtype=float)
kernel = np.array([[1, 0],
                   [0, -1]], dtype=float)

out = np.zeros((2, 2))
for i in range(2):
    for j in range(2):
        patch = image[i:i+2, j:j+2]
        out[i, j] = np.sum(patch * kernel)
print(out)
```

The first entry is `1*1 + 2*0 + 4*0 + 5*(-1) = -4`. Work the other three by hand, then run the cell and compare.

**Discuss:** The filter above responds to a difference between the top-left and bottom-right of a patch. What kind of pattern would it light up on?

**Do:** Change the filter to `[[1, 1], [1, 1]]` and predict the output before you run it.

<details><summary>Speaker notes</summary>

The second filter sums the patch, so it lights up on bright regions. One filter, one feature, every location. That is the weight sharing.

</details>

## The Layers of a CNN

A CNN stacks a few kinds of layers:

1. **Convolution.** Slides filters to make feature maps.
2. **Activation (ReLU).** Replaces negative values with zero: `max(0, x)`. This is the nonlinearity that lets the network learn anything.
3. **Pooling.** Keeps one summary value (often the maximum) from each small window. It shrinks the image and makes the result tolerant to small shifts.
4. **Flatten.** Turns the last stack of feature maps into one long vector.
5. **Dense and softmax.** A normal classifier on that vector, with a probability for each class.

**Do:** A 28 by 28 grayscale image goes into `Conv2d(1, 16, 3, padding=1)`, then `MaxPool2d(2)`, then `Conv2d(16, 32, 3, padding=1)`, then `MaxPool2d(2)`. With your team, compute the shape after each step.

<details><summary>Speaker notes</summary>

The answer is 28 by 28, then 14 by 14, then 14 by 14, then 7 by 7, with 32 channels at the end. The pooling halves the spatial size; the convolution keeps it when padding is 1.

</details>

## Check: Convolution Choices

What does weight sharing buy a CNN?

[(X)] The same pattern is detected at every position, with far fewer parameters.
[( )] It lets the network train without a nonlinearity.
[( )] It removes the need for pooling.
[( )] It makes the filter the same size as the input.

Pooling mainly helps a CNN by:

[( )] adding parameters
[(X)] summarizing small regions so small shifts matter less
[( )] removing the need for a dense layer
[( )] making the filters larger

**Do:** Compare your answers with your team and name one case where pooling would hurt.

<details><summary>Speaker notes</summary>

Pooling can hurt when exact position matters, for example a small defect in a fixed place on a scan. That is why some modern architectures use strided convolution instead.

</details>

## RNN: The Idea

A CNN reads space. An RNN reads **order**: text, speech, a stock price, a sensor stream. A feed-forward network treats every input as independent, so it cannot remember what came before.

An RNN carries a **hidden state** `h` forward through time. At each step it reads the new input and the previous state, and writes a new state:

$h_t = \tanh(x_t W_x + h_{t-1} W_h + b)$

Unrolled over a sequence, the same weights are reused at every step. That is the parallel with the CNN filter.

**Discuss:** What does the hidden state "remember" if the input at each step is a single character?

**Do:** Write the update for a hidden state with two values and one scalar input, and compute the first step from `h_0 = 0` by hand.

<details><summary>Speaker notes</summary>

The hidden state is a summary of everything seen so far. It is lossy: a fixed-size vector cannot hold an arbitrary sequence, which is why gating matters later.

</details>

## Unrolling and the Vanishing Gradient

Training an RNN uses **backpropagation through time**: unroll the recurrence, then apply the chain rule. The gradient with respect to the recurrent weights contains a product of derivatives, one per step.

Multiply numbers smaller than one many times and the product shrinks toward zero: the **vanishing gradient**. Multiply numbers larger than one and it grows without bound: the **exploding gradient**. Either way, the network cannot learn dependencies that span many steps.

Two remedies:

1. **Gradient clipping.** If the gradient norm exceeds a threshold, scale it down.
2. **Gates.** Let the network control what to keep and what to forget, so the gradient has a path that does not shrink.

**Do:** With your team, compute `0.5 ** 20` and `1.5 ** 20`. What do those numbers say about a 20-step sequence?

<details><summary>Speaker notes</summary>

`0.5 ** 20` is about one millionth; `1.5 ** 20` is about 3,000. The same multiplication, in opposite directions, breaks learning in both cases.

</details>

## LSTM: Gates for Memory

A **long short-term memory** cell keeps two state vectors: a cell state `c` that runs along the top like a conveyor belt, and a hidden state `h` that is read from it. Three gates decide what happens:

- **Forget gate `f`.** How much of the old cell state to keep.
- **Input gate `i`.** How much of a new candidate value to write.
- **Output gate `o`.** How much of the cell state to expose as the hidden state.

- **Forget gate:** $f_t = \sigma(W_f [h_{t-1}, x_t] + b_f)$
- **Input gate:** $i_t = \sigma(W_i [h_{t-1}, x_t] + b_i)$
- **Output gate:** $o_t = \sigma(W_o [h_{t-1}, x_t] + b_o)$
- **Cell state:** $c_t = f_t\, c_{t-1} + i_t\, \tilde{c}_t$
- **Hidden state:** $h_t = o_t\, \tanh(c_t)$

Because the cell state is added to, not only multiplied, a gradient can flow back through many steps without shrinking. That is the point of the design.

**Discuss:** When reading a long document, what would you want the forget gate to do at the start of a new topic?

**Do:** In your notes, draw the cell as a box with the three gates and label what each one reads.

<details><summary>Speaker notes</summary>

The forget gate lets the cell drop a detail that stopped mattering. Without it the cell can only add, so old values never leave.

</details>

## Check: RNN Choices

Why does a plain RNN struggle to learn a dependency 30 steps back?

[(X)] The gradient is a long product of derivatives that shrinks or grows.
[( )] The hidden state is reset at every step.
[( )] The input at step 30 is too small.
[( )] The learning rate is always zero.

What does the LSTM cell state make possible?

[(X)] A gradient path that can cross many steps without only being multiplied.
[( )] A filter that slides across the sequence.
[( )] A smaller input at every step.
[( )] A way to remove the hidden state.

**Do:** Compare answers, then name one task where a CNN would be the wrong tool and an RNN the right one.

<details><summary>Speaker notes</summary>

Order is the tell. If shuffling the input changes the meaning, a plain CNN or feed-forward net is the wrong tool. If the input is an image and position is the point, the CNN wins.

</details>

## Putting Them Together

A CNN reads a frame; an RNN reads the order of frames. That is the **CNN-RNN hybrid**: the CNN turns each frame into a feature vector, and the RNN reads the sequence of vectors.

A common example is action recognition. A dot moves along a row in one class and along a column in another. No single frame says which; the sequence does. The CNN sees where the dot is, and the RNN sees which way it moved.

**Do:** With your team, list the two jobs in the hybrid and say which network does each. Then name one other task where the same split would work.

<details><summary>Speaker notes</summary>

The CNN does space, the RNN does time. Video captioning, gesture recognition and sensor-event detection all use this split.

</details>

## Exercises

1. In the convolution cell, change the image to a 4 by 4 grid and the filter to 3 by 3. Compute the output shape by hand, then run it.
2. Add a second filter to the convolution cell and print both feature maps.
3. Replace the `tanh` in an RNN step with a ReLU. What changes about the hidden state over many steps?
4. Build a tiny LSTM in a library and swap it for a plain RNN on a short sequence. Compare the loss curves.

**Do:** Choose one exercise and run it before next class. Bring the output and one thing that surprised you.

<details><summary>Speaker notes</summary>

The exercises are the bridge to the assignment. The assignment asks for a manual convolution, a library CNN on MNIST, a manual RNN cell, and a character RNN; the CNN-RNN hybrid is optional practice. None of those solutions are on this page.

</details>

## Reflection

Answer two of these in a few sentences before you leave:

1. What is the one idea CNNs and RNNs share, and what does each reuse it over?
2. When does pooling help, and when could it throw away something you needed?
3. What does the LSTM cell state add that a plain hidden state does not?
4. What kind of problem would make you reach for a CNN-RNN hybrid first?

**Do:** Write your two answers in your notebook. If you are stuck, ask your team before you ask me.

<details><summary>Speaker notes</summary>

Collect the answers informally. The point is to have students state the shared trick (reuse across positions) and the split (space versus time) in their own words.

</details>

## Reflection

- **Personal:** Which feels more natural to reason about, an image or a sequence? Why?
- **Technical:** What does weight sharing buy, and what does it cost?
- **Societal:** Where do spatial or temporal models change what people can be watched or measured?
