---
layout: textbook
permalink: /Tutorials/LogicAndForwardChaining
title: "CS477: Logic and Forward Chaining by Hand"

info:
  coursenum: CS477
  eyebrow: "Tutorial"
  numbering: false
  objectives:
    - "Evaluated a propositional sentence and built a truth table for entailment"
    - "Ran modus ponens and a forward-chaining fixpoint by hand"
    - "Translated a sentence into first-order logic with quantifiers"
    - "Checked the forward-chaining result in Python"

tags:
  - logic
  - knowledge-representation
  - assignment-companion
---

## Learning Goals

By the end of this page you can evaluate a propositional sentence, check entailment with a truth table, run
forward chaining on Horn clauses, and write a sentence with a quantifier. The class deck argues why logic is brittle;
this page works the machinery.

## Propositional logic and entailment

The connectives are $$\lnot$$ (not), $$\land$$ (and), $$\lor$$ (or), $$\Rightarrow$$ (implies), $$\Leftrightarrow$$
(iff). Implication is true except when the premise is true and the conclusion is false. A knowledge base $$KB$$
**entails** a sentence $$\alpha$$, written $$KB \models \alpha$$, when every model that makes $$KB$$ true also makes
$$\alpha$$ true.

Example: $$KB$$ is (1) $$P \Rightarrow Q$$ and (2) $$P$$. Query: $$Q$$. Two symbols give four possible worlds.

| $$P$$ | $$Q$$ | $$P \Rightarrow Q$$ | $$KB$$ true? | $$Q$$ true? |
|---|---|---|---|---|
| T | T | T | yes | yes |
| T | F | F | no | - |
| F | T | T | no ($$P$$ fails) | - |
| F | F | T | no ($$P$$ fails) | - |

Exactly one world satisfies the $$KB$$, and $$Q$$ holds there, so $$KB \models Q$$. Entailment by truth table is
sound and complete, but it costs $$2^n$$ rows for $$n$$ symbols.

## Modus ponens and forward chaining

**Modus ponens** concludes $$Q$$ from $$P$$ and $$P \Rightarrow Q$$. Forward chaining applies modus ponens to Horn
clauses (at most one positive conclusion) until nothing new appears.

$$KB$$: facts $$P$$, $$Q$$; rules $$P \land Q \Rightarrow R$$, $$R \Rightarrow S$$, $$S \land P \Rightarrow T$$.

1. Known $$\{P, Q\}$$. Rule 1 fires: add $$R$$.
2. Known $$\{P, Q, R\}$$. Rule 2 fires: add $$S$$.
3. Known $$\{P, Q, R, S\}$$. Rule 3 fires: add $$T$$.

A full pass now adds nothing, so the loop stops at the fixpoint $$\{P, Q, R, S, T\}$$. The known-fact set only
grows, so a pass with no additions proves no later pass can differ.

## The same in Python

```python
facts = {"P", "Q"}
rules = [({"P", "Q"}, "R"),
         ({"R"}, "S"),
         ({"S", "P"}, "T")]

changed = True
while changed:
    changed = False
    for premises, conclusion in rules:
        if premises <= facts and conclusion not in facts:
            print(f"{' AND '.join(sorted(premises))} => {conclusion}")
            facts.add(conclusion)
            changed = True
print("Derived knowledge base:", sorted(facts))
```

Output:

```
P AND Q => R
R => S
P AND S => T
Derived knowledge base: ['P', 'Q', 'R', 'S', 'T']
```

## First-order logic in one step

Propositional logic needs a new symbol for every human. First-order logic adds quantifiers:

$$\forall x\; \mathrm{Human}(x) \Rightarrow \mathrm{Mortal}(x)$$

says "every human is mortal". The fact $$\mathrm{Human}(\mathrm{Socrates})$$ instantiates the rule with
$$x = \mathrm{Socrates}$$, and modus ponens gives $$\mathrm{Mortal}(\mathrm{Socrates})$$.

## You've succeeded when

- You can build the four-row truth table and say why $$KB \models Q$$.
- You can run the three forward-chaining steps and state the fixpoint.
- You can write "every student passed" and "someone passed" with a quantifier.

## Try this

- Add the rule $$T \Rightarrow P$$, written `({"T"}, "P")`, to the code and rerun the loop. Does it add anything?
- Add the fact $$\lnot Q$$ to the truth-table $$KB$$. What happens to the rows where the $$KB$$ is true?

## Links

- [Knowledge Representation and Logical Reasoning class deck]({{ site.lia_viewer_url }}{{ site.raw_pages_url }}Activities/liascript-knowledgelogic.md).
- [Assignment: AI By Hand 1]({{ site.baseurl }}/Assignments/AIByHand1): the same habit of working each step on paper
  before you check it in code.
