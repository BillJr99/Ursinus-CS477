<!--
author:   William M. Mongan
language: en
narrator: US English Male
comment:  Render via https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-llms-practice.md
import:   https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md
link:     https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-5
           https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap
-->

# Transformers, LLMs, and RAG: Practice and Going Further

This is the self-paced companion to the [From Sequence Models to Transformers, LLMs, and Retrieval-Augmented Generation deck](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-llms.md). Work through it after class, at your own pace: the optional GPT and tokenizer build, with its videos, walkthrough and questions.

The worked version of these ideas, with numbers you can check by hand, is in [the LLMs and RAG tutorial](https://www.billmongan.com/Ursinus-CS477/Tutorials/LlmsRag): embedding arithmetic, one attention step, and a tiny retrieval loop.

---

## Optional: Build a GPT Yourself

If you want to see a decoder-only transformer built line by line, the last two lectures of Andrej Karpathy's [*Neural Networks: Zero to Hero*](https://github.com/karpathy/nn-zero-to-hero) (MIT licensed, vendored in this repository at `files/nn-zero-to-hero`) close the loop from the bigram model of week 12 to a working GPT. This is optional and beyond what the course assesses.

[![Let's build GPT: from scratch, in code, spelled out (Andrej Karpathy)](https://img.youtube.com/vi/kCc8FmEb1nY/0.jpg)](https://www.youtube.com/watch?v=kCc8FmEb1nY)

*Video summary (text equivalent):* Starting from the same bigram character model used in the Markov Models module and a corpus of Shakespeare, Karpathy builds a decoder-only transformer one component at a time. Self-attention arrives as a problem to solve: a token needs a weighted average of the tokens before it, the weights should be *learned* rather than uniform, and masking the future with $-\infty$ before the softmax keeps the model causal. He then adds multi-head attention, positional embeddings, the feed-forward block, residual connections, and layer normalization, arriving at the architecture in the [main deck's comparison table](https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-llms.md), and notes the difference between this pretrained next-token predictor and an aligned assistant, which is Step 6a there.

The code for this lecture lives in [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT).

[![Let's build the GPT Tokenizer (Andrej Karpathy)](https://img.youtube.com/vi/zduSFxRajkE/0.jpg)](https://www.youtube.com/watch?v=zduSFxRajkE)

*Video summary (text equivalent):* Karpathy implements byte pair encoding from scratch: text becomes UTF-8 bytes, the most frequent adjacent byte pair is repeatedly merged into a new token, and the resulting merge table *is* the vocabulary. He traces many well-known LLM failures back to this one component, such as trouble spelling words and reversing strings, uneven quality across languages, weakness at arithmetic, and odd behavior on rare "glitch tokens," because the model sees only these merged fragments, not characters.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1y0KnCFZvGVf_odSfcNAws6kcDD7HsI0L?usp=sharing)

The finished tokenizer is available as [karpathy/minbpe](https://github.com/karpathy/minbpe).

**Discuss:** If a model sees tokens, not letters, why might it struggle to count the letters in a word?

**Do:** Run the tutorial's retrieval cell with a query of your own, then watch the tokenizer video and write two ways a merge table could surprise you.

<details><summary>Speaker notes</summary>

This is for the curious. The tokenizer lecture is a good one even if you skip the GPT build, because it explains a surprising number of the odd things chatbots do.

</details>

---

## Reflection

- **Personal:** Have you asked a chatbot something and could not tell where the answer came from?
- **Technical:** Which step of the pipeline (tokenize, embed, attend, retrieve, generate) would you instrument first?
- **Societal:** Who is accountable when a grounded model still answers wrongly from the retrieved text?
