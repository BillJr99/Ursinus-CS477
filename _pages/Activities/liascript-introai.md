<!--
author:   William M. Mongan
language: en
narrator: US English Male
comment:  Render via https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-introai.md
import:   https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md
link:     https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-5
           https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap
-->

# What Is Artificial Intelligence? Course Introduction and Tools

Before we write an algorithm, let's decide what "intelligence" means to a computer scientist, see where the field came from, and set up the tools we use all semester.

**By the end of today you can:**

- Sort a system into search-based or learning-based AI
- Describe an agent by its percepts, actions and performance measure
- Run a Python and NumPy cell, and compute a dot product by hand
- Name one ethical question to ask about any AI system

<details><summary>Speaker notes</summary>

Welcome to CS477. Today is about vocabulary and setup. Nothing here is hard, but we will use these words every week, so I want them to feel familiar. We finish by running code, so everyone leaves with a working environment.

</details>

## How Today Runs

| Part | What your team does |
|---|---|
| What makes something intelligent | Name one thing and where it shows |
| Two traditions | Sort three examples into the schools |
| Four waves | Place five systems on the timeline |
| The toolkit | Run a NumPy cell and say what it does |

**Do:** Move to your team and rotate roles (Manager, Recorder, Presenter, Reflector). The Recorder keeps the team's list of "what intelligence might mean".

<details><summary>Speaker notes</summary>

The plan is the shape of the meeting, not a minute-by-minute script. Let a team that is productive stay on a part a little longer.

</details>

## What Makes Something "Intelligent"?

Three everyday systems:

| System | Senses | Decides by | Learns? |
|---|---|---|---|
| Thermostat | Temperature | A fixed rule: if temp < 68, heat on | No |
| GPS routing | Map and traffic | **Searching** many possible routes | Not usually |
| Spam filter | Email text | **Statistics learned from examples** | Yes |

All three sense, decide and act. They differ in how much they must reason and how much they must learn.

**Discuss:** Which of the three would you call intelligent, and why? Where would you draw the line?

**Do:** Add one more row to the table with a system from your own phone.

<details><summary>Speaker notes</summary>

There is no right answer to the line-drawing question, and that is the point. Notice that the thermostat has no model of the world, the GPS has a model it searches, and the spam filter has a model it built from data. Those three columns are really the outline for the whole course.

</details>

## Two Traditions

1. **Knowledge-based and search-based AI** (the first half of the course). We tell the machine how the world works (states, actions, rules, probabilities), and it reasons: searching, planning and inferring.
2. **Data-driven machine learning** (the second half). We give the machine examples, and it learns the rules: regression, neural networks and beyond.

A chess program that looks ahead ten moves is doing *search*. A program that predicts your next word after reading billions of sentences is doing *learning*. Modern systems combine both.

**Discuss:** Is a chatbot search, learning, or both? What would you need to know to answer?

**Do:** Label each system in your table from the last slide as search, learning or neither.

<details><summary>Speaker notes</summary>

Take a few opinions from teams, then ask what evidence each would need. Listen for students who answer with a label and no reasoning, and ask what they would look at to check. Do not give a verdict. Tell them the language models module near the end of the term returns to this question.

</details>

## A Short History in Four Waves

1. **1950s-1960s, the founding.** Alan Turing asks "Can machines think?" and proposes the imitation game (the Turing Test). The 1956 Dartmouth workshop names the field.
2. **1960s-1980s, symbolic AI.** Intelligence as logic: represent knowledge with symbols and rules, and reason by deduction. It works in narrow domains and is brittle in the messy real world, which leads to "AI winters."
3. **1990s-2010s, probabilistic AI.** Uncertainty becomes a first-class idea: Bayesian inference, hidden Markov models and support vector machines. Deep Blue beats Kasparov (1997), a win for *search* plus *evaluation heuristics*.
4. **2012 to today, deep learning and generative AI.** Neural networks trained on massive data dominate vision, speech and language. AlphaGo (2016) combines deep learning *and* search.

Every wave is still with us, and you will implement ideas from all four.

**Discuss:** Why might symbolic AI have worked in narrow domains and failed in messy ones?

**Do:** Match each wave to one system you used this week.

<details><summary>Speaker notes</summary>

Give teams a minute with the Discuss and take two or three answers. Listen for students who can say what each wave changed relative to the one before it. For the Do, ask a few teams to name a system and the wave they matched it to, and invite the class to disagree. Note that the waves overlap.

</details>

## Four Ways to Define AI

| | **Humanly** | **Rationally** |
|---|---|---|
| **Thinking** | Cognitive modeling: simulate human thought | "Laws of thought": correct logical inference |
| **Acting** | The Turing Test: behave like a person | **Rational agents: act to best achieve goals** |

We use the **rational agent** view. An **agent** perceives its **environment** through **sensors** and acts on it through **actuators**, choosing actions that maximize its expected **performance measure**.

**Discuss:** Why might "act rationally" be a better engineering goal than "act like a human"?

**Do:** Pick one cell of the table and name a system that fits it.

<details><summary>Speaker notes</summary>

Let teams argue both sides before you comment. Listen for reasons that mention measuring success, not just copying people. For the Do, ask each team to say which cell they chose and what the system does there. Mention that all four quadrants appear in the news, so students recognize the vocabulary.

</details>

## Example: A Vacuum Agent

A vacuum cleaner in a two-room world:

1. **Percepts:** which room it is in, and whether that room is dirty.
2. **Actions:** `Left`, `Right`, `Suck`.
3. **Performance measure:** +1 point per clean room per time step.
4. **A rational rule:** if dirty, `Suck`; otherwise move to the other room.

Rationality is *not* omniscience. The agent does the best it can given its percepts, not with perfect knowledge of the future.

**Discuss:** Suppose moving costs one point. Is the rule still rational? What changes?

**Do:** Write the percepts, actions and performance measure for an AI system you used this week.

<details><summary>Speaker notes</summary>

Give teams a few minutes to work through the moving-cost case with the vacuum rule before taking answers. Ask them to say what they changed and why. Listen for students who change the rule without changing the performance measure first. Close by asking who chose the performance measure for the system each team described.

</details>

## Where We Are Going

- **Weeks 0-1:** what AI is, the tools, agents and state-space search
- **Weeks 2-3:** optimization and genetic algorithms, then informed and heuristic search
- **Weeks 4-6:** probability, Bayesian inference, MDPs and HMMs, then reinforcement learning and data features
- **Weeks 7-9:** the learning core: regression, perceptrons and SVMs, neural networks, CNNs and RNNs
- **Weeks 10-11:** GANs, decision trees, clustering and PCA
- **Weeks 12-13:** transformers and language models, then logic and reasoning
- **Weeks 14-15:** explainable and responsible AI, review and the wrap-up

**Discuss:** Which topic do you most want to understand by the end of the term?

**Do:** Write your answer on an index card or in the chat so we can come back to it in the last week.

<details><summary>Speaker notes</summary>

The first half asks how to make good decisions when we know the rules. The second half asks how to find the rules from data. Keep the syllabus open for exact dates, since weeks shift.

</details>

---

**Day 1 ends here.** You have the vocabulary: what the field means by intelligence, the schools behind it, and the waves of its history. Day 2 opens your toolkit and ends with the ethics you carry into every model.

---

## Your Toolkit: Python, Jupyter and Colab

We use **Python 3**, **NumPy** and **Matplotlib** in **Jupyter notebooks** that run in your browser through **Google Colab**. You install nothing.

- A notebook is a sequence of **cells**: text cells and code cells you can run and edit.
- Look for the **Open In Colab** badges in our modules.
- Habit: **read a cell, predict what it prints, run it, reconcile.**

<!-- run: id=cs477-liascript-introai-1 viz=env -->
```python
import math

# 1. Variables and f-strings
course = "CS477"
print(f"Welcome to {course}!")

# 2. Lists and loops: score a tiny "agent" that cleans 3 rooms
rooms = ["dirty", "clean", "dirty"]
score = sum(1 for r in rooms if r == "dirty")  # rooms it can clean
print("Rooms the agent can clean:", score)

# 3. Functions: Euclidean distance, our first "similarity" measure
def distance(p, q):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p, q)))

print("Distance from (0,0) to (3,4):", distance((0, 0), (3, 4)))
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-introai-1) <!-- code-viz link -->

**Discuss:** Before you run it, what do you expect the last line to print?

**Do:** Run the cell. Then change one room to `"clean"` and predict the new score.

<details><summary>Speaker notes</summary>

Have students write a prediction for the last line before anyone runs the cell, then compare. After the run, ask students who were wrong what they expected and why. For the second part, ask teams to predict the new score and then check. Stress the habit: predict, run, reconcile.

</details>

## NumPy in Three Moves

NumPy gives us fast arrays, the data structure under every model we build.

<!-- run: id=cs477-liascript-introai-2 viz=env -->
```python
import numpy as np

# Move 1: make arrays
x = np.array([1.0, 2.0, 3.0])
w = np.array([0.5, -1.0, 2.0])

# Move 2: elementwise math (no loops!)
print("x * w =", x * w)

# Move 3: the dot product, the single most important operation in ML
print("x . w =", x @ w)   # 1*0.5 + 2*(-1) + 3*2 = 4.5
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-introai-2) <!-- code-viz link -->

By hand, the dot product is:

1. Multiply pairwise: $1 \times 0.5 = 0.5$, $2 \times (-1) = -2$, $3 \times 2 = 6$. Each feature times its weight.
2. Add them up: $0.5 - 2 + 6 = 4.5$. One number summarizes the whole vector.

**Discuss:** What does a large positive weight say about its feature?

**Do:** Change `w` so that `x @ w` is exactly 0, and check it by hand.

<details><summary>Speaker notes</summary>

Give teams a minute with the Discuss and take a few answers. Listen for students who talk about both the size and the sign of a weight. For the Do, ask a few teams to read out their weights and show the by-hand check. Common mistake: choosing all-zero weights, which satisfies the task but teaches nothing. Preview regression and neural networks briefly.

</details>

## Ethics From Day One

AI systems shape decisions about credit, hiring, healthcare, policing and information. We pair every technique with a question:

- Search and optimization: *what objective are we optimizing, and who chose it?*
- Probabilistic inference: *what happens when base rates differ across groups?*
- Machine learning: *where did the data come from, and whom does it represent?*
- Generative AI: *what are the costs of scale, in attribution, labor and energy?*

**Discuss:** Pick an AI system you used this week. What are its percepts, actions and performance measure, and who benefits when it performs well?

**Do:** Write one sentence naming the person most affected if that system is wrong.

**You've succeeded when** your sentence names a real person or group and says what goes wrong for them.

<details><summary>Speaker notes</summary>

We return to these questions formally in the Explainable and Responsible AI module, but I want you to raise them in every module. If you are not sure where to start, ask who chose the performance measure.

</details>

## Check Yourself

Under the rational-agent definition, an agent is intelligent when it...

[( )] perfectly imitates human behavior.
[(X)] selects actions expected to maximize its performance measure, given its percepts.
[( )] always finds the true optimal action, using complete knowledge of the world.
[( )] uses a neural network.

Which pairing correctly matches a system to its dominant AI tradition?

[( )] Spam filter → state-space search; GPS routing → learning from examples.
[(X)] GPS routing → state-space search; spam filter → learning from examples.
[( )] Thermostat → deep learning; GPS routing → expert systems.
[( )] Spam filter → logic-based deduction; thermostat → reinforcement learning.

**Further exploration:**

- Skim the opening chapter of *Machine Learning Systems* (see the syllabus readings). Models are a small part of a much larger pipeline.
- Browse Chris Tralie's Ursinus CS 477 materials at [https://ursinusai.github.io/F2025/](https://ursinusai.github.io/F2025/) and his [lecture video playlist](https://youtube.com/playlist?list=PLxGzv4uunL66am0572y8wLxVwQY67wZL_) for another voice on the same topics.

<details><summary>Speaker notes</summary>

After the quiz, ask students who missed a question to explain which option they picked and why. Send them back to the vacuum agent slide and the table comparing the three everyday systems. Ask for specific evidence from those slides, not general impressions.

</details>

## Reflection

Take five minutes and write one sentence for each of these.

- **Personal.** What idea from today changed how you think about a system you use every day?
- **Technical.** What is one question you still have about the field and where it is going?
- **Societal.** Who benefits and who is affected by the AI you saw today?

**Do:** Post your three sentences in the team chat before you leave.

<details><summary>Speaker notes</summary>

Collect the personal line informally. The point is that the technical work connects to a system they already use and to a decision that lands on someone else.

</details>
