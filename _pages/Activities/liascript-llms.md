# From Sequence Models to Transformers, LLMs, and Retrieval-Augmented Generation
<!--
author:   William M. Mongan
language: en
narrator: US English Male
comment:  Render via https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-llms.md
import:   https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md
link:     https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-5
           https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap
-->

# From Sequence Models to Transformers, LLMs, and Retrieval-Augmented Generation

Today connects what you have built (dot products, gradients, backpropagation, softmax, probability, even reinforcement learning) to the systems that dominate AI now: **large language models (LLMs)**. You already know the parts. We assemble them in six steps, from words as numbers to a chatbot grounded in your own documents.

**By the end of today you can:**

- Explain what an embedding is and why it beats a one-hot vector
- Compute attention weights from a query and keys
- Say how a transformer differs from an RNN, and GPT from BERT
- Describe the three stages of RLHF
- Describe the four steps of RAG, and say where a wrong answer might come from

**The staircase:**

1. Words to vectors (embeddings)
2. Vectors in order (RNNs)
3. Sequence in, sequence out (seq2seq)
4. Look where it matters (attention)
5. Attention is all you need (transformers, GPT and BERT)
6. Make it useful and grounded (RLHF and RAG)

<details><summary>Speaker notes</summary>

This is our last module, so the main job is to show you that nothing here is magic. Every step reuses an idea from earlier in the term. As we climb, point to where you have seen each piece. At the end there is a table that maps each part of an LLM to the week where you learned its idea.

</details>

## Step 1: Words as Vectors

A neural network eats numbers, not words. One-hot vectors make every pair of words equally far apart, so "cat" is as far from "kitten" as from "carburetor." An **embedding** learns a dense vector for each word so that words used similarly get nearby vectors.

**word2vec, in four steps:**

1. A tiny network takes a word and predicts its neighbors in real sentences with a softmax. It is a fill-in-the-blank game.
2. Train it with backpropagation on billions of sentences.
3. Throw the network away and **keep the learned weights**. Each word's weight row is its embedding.
4. Geometry appears for free: $\mathrm{vec}(\text{king}) - \mathrm{vec}(\text{man}) + \mathrm{vec}(\text{woman}) \approx \mathrm{vec}(\text{queen})$.

[![Word Embedding and Word2Vec, Clearly Explained!!! (StatQuest)](https://img.youtube.com/vi/viZrOnJclY0/0.jpg)](https://www.youtube.com/watch?v=viZrOnJclY0)

*Video summary (text equivalent):* StatQuest shows how a small neural network trained to predict neighboring words ends up assigning each word a vector of weights, why similar words receive similar vectors, and how negative sampling makes training tractable.

<!-- run: id=cs477-liascript-llms-1 viz=env -->
```python
import numpy as np

# Toy 4-word embedding space (2 dimensions for drawing; real ones use 300-12,000)
emb = {
    "king":  np.array([0.9, 0.8]),
    "queen": np.array([0.9, 0.2]),
    "man":   np.array([0.1, 0.8]),
    "woman": np.array([0.1, 0.2]),
}
analogy = emb["king"] - emb["man"] + emb["woman"]
sims = {w: float(v @ analogy / (np.linalg.norm(v) * np.linalg.norm(analogy)))
        for w, v in emb.items()}
print("king - man + woman is closest to:",
      max(sims, key=sims.get), " (cosine sims:", {k: round(s,2) for k,s in sims.items()}, ")")
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-llms-1) <!-- code-viz link -->

**Discuss:** Which word do you expect "king - man + woman" to land closest to? Why?

**Do:** Run the cell. Then add a word of your own to the dictionary and see where it falls.

<details><summary>Speaker notes</summary>

The toy space has two dimensions so we can draw it. Real embeddings have hundreds or thousands. The point is that "similar use" turns into "close together," and then arithmetic on meanings becomes arithmetic on vectors. The similarity measure here is the cosine, which is the dot product you know, divided by the lengths.

</details>

## Step 2: Recap, RNNs Read in Order

An RNN or LSTM carries a hidden state from word to word:

$$h_t = f(W_x x_t + W_h h_{t-1} + b).$$

That gives it memory. It has two weaknesses. Everything must squeeze through one fixed-size state, so by word 100 the network has largely forgotten word 3. And it must run one word at a time, which is slow to train.

**Discuss:** Why does a fixed-size state hurt more on a long paragraph than on a short phrase?

**Do:** Write one sentence naming the weakness you most want a better model to fix.

<details><summary>Speaker notes</summary>

Keep these two weaknesses in mind, because steps 3 through 5 are the escape route. We want the model to look back at any word directly, and we want it to process all the words at once.

</details>

## Step 3: Seq2seq, an Encoder Talks to a Decoder

Translation maps a sequence to a sequence of a different length.

1. The **encoder** RNN reads the source sentence and compresses it into a final state, a "thought vector."
2. The **decoder** RNN starts from that state and emits the target sentence one token at a time, feeding each output back in as the next input.
3. Training maximizes the probability of the correct next token at each step, using the chain rule of probability:

$$P(y_1,\dots,y_m \mid x) = \prod_{t=1}^{m} P(y_t \mid y_{<t}, x).$$

[![Sequence-to-Sequence (seq2seq) Encoder-Decoder Neural Networks, Clearly Explained!!! (StatQuest)](https://img.youtube.com/vi/L8HKweZIOmg/0.jpg)](https://www.youtube.com/watch?v=L8HKweZIOmg)

*Video summary (text equivalent):* StatQuest walks through translating English to Spanish with an LSTM encoder that summarizes the input and an LSTM decoder that unrolls the translation, highlighting the fixed-size bottleneck between them.

**The bottleneck:** a whole paragraph has to fit into one vector, so long inputs degrade badly.

**Discuss:** Where in this picture do you see the chain rule from the probability module?

**Do:** Write the product for a three-word output sentence.

<details><summary>Speaker notes</summary>

Give students a couple of minutes to write the product on paper, then have a neighbor check it. Watch for factors written without the conditioning on earlier words. Ask what each factor means in the decoder's loop. The bottleneck is what motivates attention in the next step.

</details>

## Step 4: Attention, Look Where It Matters

Instead of one summary vector, let the decoder look back at **every** encoder position each time it emits a word, weighting them by relevance:

1. **Score:** compare the decoder's current state (the **query** $q$) with each encoder state (the **keys** $k_i$) with a dot product, $s_i = q \cdot k_i$.
2. **Normalize:** $\alpha_i = \mathrm{softmax}(s_i)$, so the weights are positive and sum to 1.
3. **Blend:** context $= \sum_i \alpha_i v_i$, a weighted average of the encoder **values**.

For matrices $Q, K, V$:

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$

The $\sqrt{d_k}$ keeps the dot products from saturating the softmax.

[![Attention for Neural Networks, Clearly Explained!!! (StatQuest)](https://img.youtube.com/vi/PSs6nxngL6k/0.jpg)](https://www.youtube.com/watch?v=PSs6nxngL6k)

*Video summary (text equivalent):* StatQuest adds attention to the seq2seq model, showing how similarity scores between decoder and encoder states become softmax weights that let each output word draw directly on the most relevant input words, fixing the long-sentence bottleneck.

<!-- run: id=cs477-liascript-llms-2 viz=env -->
```python
import numpy as np

def softmax(x): e = np.exp(x - x.max()); return e / e.sum()

# 3 encoder positions ("the", "black", "cat"), d=4
K = V = np.array([[1., 0., 0., 1.],
                  [0., 1., 0., 1.],
                  [0., 0., 1., 1.]])
q = np.array([0.1, 0.2, 2.0, 1.0])       # decoder is about to say "gato" -> should attend to "cat"

scores  = K @ q / np.sqrt(4)
weights = softmax(scores)
print("attention weights over ['the','black','cat']:", np.round(weights, 2))
print("context vector:", np.round(weights @ V, 2))
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-llms-2) <!-- code-viz link -->

**Discuss:** The query most resembles the third key. What fraction of the attention do you expect on "cat"?

**Do:** Run the cell, then change `q` so most of the attention lands on "black."

<details><summary>Speaker notes</summary>

Collect written guesses before anyone runs the cell, then compare them with the printed weights. Ask students who guessed low or high what they assumed about softmax. Remind them that nothing has been learned here, since this is pure geometry, and that training shapes the queries and keys. For the Do, ask what changed in `q` and why. Point out the three operations: a dot product from week one, a softmax from logistic regression, and a weighted average, which is an expectation from the probability module.

</details>

## Step 5: Transformers

The 2017 transformer removes the RNN and keeps only attention:

1. **Self-attention:** every token queries every other token in the same sentence, in parallel. **Positional encodings** added to the embeddings preserve word order.
2. **Multi-head:** several attentions at once, so one head can track syntax while another tracks coreference.
3. **Stack:** attention, feed-forward layers, residual connections and layer norm, repeated dozens of times.
4. **Scale:** it is all matrix multiplication, which GPUs do very fast. That is what made billions of parameters possible.

[![Transformer Neural Networks, ChatGPT's foundation, Clearly Explained!!! (StatQuest)](https://img.youtube.com/vi/zxQyTK8quyY/0.jpg)](https://www.youtube.com/watch?v=zxQyTK8quyY)

*Video summary (text equivalent):* StatQuest assembles a miniature transformer for English to Spanish translation from word embeddings, positional encoding, self-attention, and residual connections, with each component reduced to arithmetic you can check by hand.

| | **Decoder-only (GPT family)** | **Encoder-only (BERT family)** |
|---|---|---|
| Attention | causal: each token sees only the past | bidirectional: sees the whole input |
| Pretraining game | predict the *next* token | fill in *masked* tokens |
| Superpower | generating text | understanding and embedding text |
| Role today | the chatbot | the retriever (Step 6b) |

[![Encoder-Only Transformers (like BERT) for RAG, Clearly Explained!!! (StatQuest)](https://img.youtube.com/vi/GDN649X_acE/0.jpg)](https://www.youtube.com/watch?v=GDN649X_acE)

*Video summary (text equivalent):* StatQuest explains how BERT-style models read a whole passage at once to produce context-aware embeddings, and why that makes them the natural engine for finding relevant documents in retrieval-augmented generation.

**Discuss:** Why must a text generator be causal, while an embedding model need not be?

**Do:** Fill in the table's last row in your own words, without looking at the slide.

<details><summary>Speaker notes</summary>

Ask students to think about what each model has available at the moment it works. Listen for answers that blame size or training data instead of the task. Have them fill in the last row from memory and compare with the table. Summarize as one skeleton with two body plans.

</details>

## Optional: Build a GPT Yourself

If you want to see a decoder-only transformer built line by line, the last two lectures of Andrej Karpathy's [*Neural Networks: Zero to Hero*](https://github.com/karpathy/nn-zero-to-hero) (MIT licensed, vendored in this repository at `files/nn-zero-to-hero`) close the loop from the bigram model of week 12 to a working GPT. This is optional and beyond what the course assesses.

[![Let's build GPT: from scratch, in code, spelled out (Andrej Karpathy)](https://img.youtube.com/vi/kCc8FmEb1nY/0.jpg)](https://www.youtube.com/watch?v=kCc8FmEb1nY)

*Video summary (text equivalent):* Starting from the same bigram character model used in the Markov Models module and a corpus of Shakespeare, Karpathy builds a decoder-only transformer one component at a time. Self-attention arrives as a problem to solve: a token needs a weighted average of the tokens before it, the weights should be *learned* rather than uniform, and masking the future with $-\infty$ before the softmax keeps the model causal. He then adds multi-head attention, positional embeddings, the feed-forward block, residual connections, and layer normalization, arriving at the architecture in the table above, and notes the difference between this pretrained next-token predictor and an aligned assistant, which is Step 6a.

The code for this lecture lives in [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT).

[![Let's build the GPT Tokenizer (Andrej Karpathy)](https://img.youtube.com/vi/zduSFxRajkE/0.jpg)](https://www.youtube.com/watch?v=zduSFxRajkE)

*Video summary (text equivalent):* Karpathy implements byte pair encoding from scratch: text becomes UTF-8 bytes, the most frequent adjacent byte pair is repeatedly merged into a new token, and the resulting merge table *is* the vocabulary. He traces many well-known LLM failures back to this one component, such as trouble spelling words and reversing strings, uneven quality across languages, weakness at arithmetic, and odd behavior on rare "glitch tokens," because the model sees only these merged fragments, not characters.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1y0KnCFZvGVf_odSfcNAws6kcDD7HsI0L?usp=sharing)

The finished tokenizer is available as [karpathy/minbpe](https://github.com/karpathy/minbpe).

**Discuss:** If a model sees tokens, not letters, why might it struggle to count the letters in a word?

**Do:** Choose one lecture to watch after class.

<details><summary>Speaker notes</summary>

This is for the curious. The tokenizer lecture is a good one even if you skip the GPT build, because it explains a surprising number of the odd things chatbots do.

</details>

## Step 6a: RLHF, Teaching the Model to Be Helpful

A pretrained LLM only imitates its training text. **Reinforcement learning from human feedback** aligns it with what users want:

1. **Supervised fine-tuning:** humans write good responses and the model imitates them.
2. **Reward model:** humans *rank* pairs of responses, and a second network learns to predict the rankings. It is a learned performance measure.
3. **RL step:** the LLM is the *agent*, a response is an *action*, and the reward model gives the *reward*. A policy-gradient method (PPO) updates the LLM.

[![Reinforcement Learning with Human Feedback (RLHF), Clearly Explained!!! (StatQuest)](https://img.youtube.com/vi/qPN_XZcJf_s/0.jpg)](https://www.youtube.com/watch?v=qPN_XZcJf_s)

*Video summary (text equivalent):* StatQuest traces the three RLHF stages (supervised fine-tuning, preference-based reward modeling, and policy optimization) and shows how chatbots like ChatGPT are steered from raw next-word predictors into helpful assistants.

**Discuss:** Whose preferences end up in the reward model? Why might that matter?

**Do:** Match each RLHF stage to a week of the course.

<details><summary>Speaker notes</summary>

For the Do, let students match stages to weeks in pairs before comparing across the room. Accept any defensible match and ask for the reasoning. For the Discuss, ask who the rankers are and who is missing. Connect the answers to the ethics questions from the first day.

</details>

## Step 6b: RAG, Grounding the Model in Your Documents

LLMs **hallucinate**: they produce plausible text, not verified facts, and they know nothing after their training cutoff or inside your private files. **Retrieval-augmented generation (RAG)** addresses both without retraining:

1. **Index:** split documents into chunks, embed each chunk with a BERT-style encoder, and store the vectors in a **vector database**.
2. **Retrieve:** embed the question and fetch the $k$ nearest chunks (cosine similarity, the dot product again).
3. **Augment:** paste those chunks into the prompt as context.
4. **Generate:** the LLM answers from the supplied context, and can cite it.

Two hands-on paths, one visual and one code-first. Either makes a good final-project extension:

[![Build a RAG Based LLM App in 20 Minutes! | Full Langflow Tutorial](https://img.youtube.com/vi/rz40ukZ3krQ/0.jpg)](https://www.youtube.com/watch?v=rz40ukZ3krQ)

*Video summary (text equivalent):* a drag-and-drop walkthrough of Langflow that wires document loading, chunking, embedding, a vector store, and an LLM into a working RAG chatbot with no code, useful for seeing the RAG dataflow as a diagram.

[![How to Build a Local AI Agent With Python (Ollama, LangChain & RAG)](https://img.youtube.com/vi/E4l91XKQSgw/0.jpg)](https://www.youtube.com/watch?v=E4l91XKQSgw)

*Video summary (text equivalent):* builds the same pipeline in Python, running an open-weights model locally with Ollama, embedding documents, retrieving with LangChain, and answering questions over private data entirely on your own machine, with no API keys and no data leaving your laptop.

**Discuss:** A RAG chatbot cites an off-topic chunk. Which of the four steps failed?

**Do:** Sketch the four steps as boxes and arrows, and label what flows between them.

<details><summary>Speaker notes</summary>

Have students sketch the pipeline first, then use the sketch to locate the failure. Ask what evidence at each step would tell them which box broke. Listen for answers that blame the language model without checking what it was given. Mention the local path: if documents are sensitive, running everything on your own machine means they never leave it.

</details>

## The Whole Course in One Table

| LLM component | Where you learned the underlying idea |
|---|---|
| Embedding lookup, $QK^\top$ scores | Dot products (intro), linear layers (neural networks) |
| Softmax over tokens | Logistic regression, neural networks |
| $P(y_t \mid y_{<t})$ factorization | Chain rule of probability |
| Training by gradient descent and backprop | Regression, neural networks |
| Attention as weighted expectation | Expectation (probability) |
| RLHF | Reinforcement learning |
| Retrieval by nearest vectors | Distances and k-NN (unsupervised learning) |
| "Should we deploy it?" | Explainable and responsible AI |

**Responsible deployment:**

- **Hallucination:** generation samples from $P(\text{next token})$, not a lookup. Require RAG grounding or human review for factual claims.
- **Provenance and labor:** pretraining text and RLHF rankings carry the choices, and the working conditions, of the people who made them.
- **Cost:** training frontier models takes megawatt-hours. Retrieval plus small models often beat brute scale on domain tasks (see the *Machine Learning Systems* readings on efficient AI and operations).
- **Privacy:** the local-agent path exists so sensitive documents never leave your machine.

**Discuss:** An LLM asserts something false about a living person. Which stage or stages bear responsibility, and which interventions (better rewards, grounding, restricting it to retrieval) would you require before deployment?

**Do:** Pick one row of the table and explain it to a teammate in 30 seconds.

<details><summary>Speaker notes</summary>

If you came in thinking LLMs were a different kind of thing from everything else we did, I hope this table changes your mind. It is the same set of ideas, assembled at scale. And that is why the last row matters. Knowing how it works is what lets you decide whether it should be deployed.

</details>

## Check Yourself and Where Next

[[MC]]
Why did attention displace the seq2seq bottleneck design?
- ( ) Attention has fewer parameters.
- (x) It lets each output step draw on *all* encoder positions via learned softmax weights, instead of one fixed-size summary vector.
- ( ) It removes the need for word embeddings.
- ( ) It guarantees factual outputs.

[[MC]]
In RLHF, the "reward" that fine-tunes the LLM comes from:
- ( ) the cross-entropy loss on next-token prediction.
- ( ) a rule-based grammar checker.
- (x) a learned model trained on human preference rankings of candidate responses.
- ( ) the vector database's similarity scores.

[[MC]]
A RAG system answers your question incorrectly, citing a retrieved chunk that is off-topic. Which staircase step failed?
- ( ) Step 1: the embeddings do not exist.
- (x) Step 6b's retrieval: the question and the relevant chunk were not near neighbors in embedding space.
- ( ) Step 4: softmax normalization.
- ( ) Step 6a: the reward model.

**Where to go next:**

- *Machine Learning for Engineers*, Chapter 8 (Transformers), for the full mathematical treatment.
- The *Machine Learning Systems* book (syllabus readings) for serving, scaling and monitoring models in production.
- Chris Tralie's [Ursinus AI course materials](https://ursinusai.github.io/F2025/) and [lecture playlist](https://youtube.com/playlist?list=PLxGzv4uunL66am0572y8wLxVwQY67wZL_) for a complementary path through the same territory.

<details><summary>Speaker notes</summary>

Thank you for a great semester. If one of these questions tripped you up, go back to the step it names and rerun the code cell there. And the final project is a good place to try the RAG path.

</details>

## Further Reading

These are optional. Use them after class if you want more depth.

- [Karpathy, Zero to Hero, Lecture 8: Let's Build the GPT Tokenizer (Video)](https://www.youtube.com/watch?v=zduSFxRajkE)
- [Karpathy, Zero to Hero, Lecture 8 Notebook on Google Colab: Byte Pair Encoding with minbpe](https://colab.research.google.com/drive/1y0KnCFZvGVf_odSfcNAws6kcDD7HsI0L?usp=sharing)
