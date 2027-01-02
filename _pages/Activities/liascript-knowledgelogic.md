<!--
author:   William M. Mongan
language: en
narrator: US English Male
comment:  Render via https://www.billmongan.com/LiaScript/?https://raw.githubusercontent.com/BillJr99/Ursinus-CS477/gh-pages/_pages/Activities/liascript-knowledgelogic.md
import:   https://raw.githubusercontent.com/liascript/CodeRunner/master/README.md
link:     https://cdn.jsdelivr.net/gh/BillJr99/Ursinus-Boilerplate-Assets@main/css/liascript-custom.css?v=2025-08-23-5
           https://fonts.googleapis.com/css2?family=Lexend+Deca&display=swap
-->

# Knowledge Representation and Logical Reasoning

Search finds answers by *trying things*. A **knowledge-based agent** finds them by *thinking*. It stores facts and rules in a **knowledge base (KB)** and derives new conclusions by **inference**. Today we build that machinery with propositional logic and inference rules, take a quick look at first-order logic and expert systems, and see why AI moved toward probability.

**By the end of today you can:**

- Evaluate a propositional sentence, including implication
- Say what $KB \models \alpha$ means, and check it with a truth table
- Run forward chaining on a set of Horn clauses
- Translate a sentence into first-order logic with quantifiers
- Explain why expert systems were brittle

<details><summary>Speaker notes</summary>

Logic gives us certainty, and that is both its strength and the reason it fails on real data. We will build the engine today and break it on the last slide, and then contrast it with the probability and learning we have already built.

</details>

## How Today Runs

| Part | What your team does |
|---|---|
| The locked-room detective | Write the facts and the rule for one case |
| Propositional logic | Check one entailment by hand |
| Forward chaining | Fire the rules and list the new facts |
| First-order logic and experts | Say where the rules break down |

**Do:** Move to your team and rotate roles (Manager, Recorder, Presenter, Reflector). The Recorder keeps the team's list of the rule that failed.

<details><summary>Speaker notes</summary>

The plan is the shape of the meeting, not a minute-by-minute script. Let a team that is productive stay on a part a little longer.

</details>

## The Locked-Room Detective

A detective reasons: "The window was locked from the inside. If the window was locked from the inside, the intruder used the door. So the intruder used the door."

There is no trial and error here. Known facts combine with a rule to give a fact nobody observed. That pattern is **modus ponens**:

$$
\frac{P, \quad P \Rightarrow Q}{Q}
$$

"From $P$ and $P \Rightarrow Q$, conclude $Q$." A knowledge-based agent does this thousands of times per second.

**Discuss:** Where does the detective's rule come from, and what if it is wrong?

**Do:** Write one everyday inference of your own in the form "$P$, and if $P$ then $Q$, so $Q$".

<details><summary>Speaker notes</summary>

Give the Discuss a minute of open talk. Press on where rules come from in a real system. Ask what the agent would do with a wrong rule. We will return to this on the last two slides, so jot down their ideas.

</details>

## Propositional Logic

Sentences are built from symbols ($P$, $Q$, `Rain`) and connectives:

| Connective | Symbol | True when... |
|---|---|---|
| Negation | $\lnot P$ | $P$ is false |
| Conjunction | $P \land Q$ | both are true |
| Disjunction | $P \lor Q$ | at least one is true |
| Implication | $P \Rightarrow Q$ | always, except when $P$ is true and $Q$ is false |
| Biconditional | $P \Leftrightarrow Q$ | both have the same value |

A **model** assigns true or false to every symbol. A sentence is **satisfiable** if some model makes it true, and **valid** if every model does.

**Entailment** is the key definition:

$$
KB \models \alpha \quad \iff \quad \text{every model that makes } KB \text{ true also makes } \alpha \text{ true.}
$$

So $\alpha$ is guaranteed by what we know. No possible world consistent with the KB makes it false.

**Discuss:** Why is $P \Rightarrow Q$ true when $P$ is false?

**Do:** Write the truth table for $P \Rightarrow Q$ and for $\lnot P \lor Q$. Compare them.

<details><summary>Speaker notes</summary>

Students often fight the false-premise row, so let them argue it. If they stay stuck, ask them to imagine breaking a promise and name the exact conditions under which the promise is broken. Then have them compare their two truth tables row by row and say what they notice.

</details>

## Checking Entailment by Truth Table

KB: (1) $R \Rightarrow W$ ("if it rained, the grass is wet") and (2) $R$ ("it rained"). Query: $W$?

There are $2^2 = 4$ worlds:

| $R$ | $W$ | $R \Rightarrow W$ | KB true? | $W$ true? |
|---|---|---|---|---|
| T | T | T | yes | yes |
| T | F | F | no | - |
| F | T | T | no ($R$ fails) | - |
| F | F | T | no ($R$ fails) | - |

Exactly one world satisfies the KB, and $W$ holds there, so $KB \models W$.

1. Entailment is **model checking**: only look at rows where the KB is true.
2. The table has $2^n$ rows for $n$ symbols. It is sound and complete, but exponential.
3. Practical systems use inference rules, resolution or fast **SAT solvers** instead.

**Discuss:** How many rows would a KB with 30 symbols need?

**Do:** Add the fact $\lnot W$ to the KB and redo the table. What happens?

<details><summary>Speaker notes</summary>

Ask for the row count in the Discuss before you reveal it, and let students compute it with a calculator if they need to. For the Do, let teams work the table and say out loud what they see. Listen for them to notice that something unusual happens to the rows where the KB is true. Use that to talk about consistency.

</details>

## Forward Chaining

For **Horn clauses** (at most one positive conclusion, like $A \land B \Rightarrow C$), inference is efficient. Apply modus ponens until nothing new appears. This is **forward chaining**. Its mirror image, **backward chaining**, starts from the query and works back, like recursion.

KB: facts $A$, $B$; rules $A \land B \Rightarrow C$, $C \Rightarrow D$, $D \land B \Rightarrow E$.

1. Known $\{A, B\}$. Rule 1 fires and adds $C$.
2. Known $\{A, B, C\}$. Rule 2 fires and adds $D$.
3. Known $\{A, B, C, D\}$. Rule 3 fires and adds $E$. We have reached a fixpoint.

<!-- run: id=cs477-liascript-knowledgelogic-1 viz=env -->
```python
facts = {"A", "B"}
rules = [({"A", "B"}, "C"),
         ({"C"}, "D"),
         ({"D", "B"}, "E")]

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
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-liascript-knowledgelogic-1) <!-- code-viz link -->

**Discuss:** Why can the loop stop when a full pass adds nothing?

**Do:** Add the rule `({"E"}, "F")` and rerun. Then add a rule whose premise is never known. What does the loop do with it?

<details><summary>Speaker notes</summary>

Ask students to explain the stopping condition in their own words before you hint at it. Prompt them with what can change from pass to pass. For the Do, watch for students who expect the unknown-premise rule to fire. Ask them to trace one pass with the pencil.

</details>

## First-Order Logic in One Slide

Propositional logic needs a new symbol for every human. **First-order logic** adds objects, relations and quantifiers:

- $\forall x\; \mathrm{Human}(x) \Rightarrow \mathrm{Mortal}(x)$ for "for all $x$..."
- $\exists x\; \mathrm{Enrolled}(x, \mathrm{CS477}) \land \mathrm{Loves}(x, \mathrm{Logic})$ for "there exists..."

The classic syllogism becomes mechanical:

1. $\forall x\; \mathrm{Human}(x) \Rightarrow \mathrm{Mortal}(x)$ (rule)
2. $\mathrm{Human}(\mathrm{Socrates})$ (fact)
3. Instantiate the rule with $x = \mathrm{Socrates}$, then apply modus ponens to get $\mathrm{Mortal}(\mathrm{Socrates})$.

FOL powers Prolog, semantic-web ontologies and database queries. SQL's `WHERE` clause is a fragment of it.

**Discuss:** Why is "every student passed" a hard sentence to write in propositional logic?

**Do:** Write "someone in this room has a laptop" and "everyone in this room has a laptop" in FOL.

<details><summary>Speaker notes</summary>

Let teams write both sentences, then compare them across teams. Look for the connective each team chose with each quantifier. Common slips are with the universal sentence, so ask teams to read their formula back in plain English and check that it says what they mean.

</details>

## Expert Systems: Triumph and Brittleness

In the 1970s and 80s, **expert systems** such as MYCIN (infections), DENDRAL (chemistry) and XCON (configuring computers) encoded hundreds of `IF-THEN` rules from specialists. Within their domains they matched expert performance.

They faded for reasons that shape the rest of this course:

| Weakness | The fix, earlier in this course |
|---|---|
| Rules need certainty, and real evidence is noisy | Probability and Bayesian inference |
| Experts must write the rules by hand | Learning rules and models from data |
| No graceful behavior outside the rule set | Statistical generalization, ensembles |

Knowledge representation did not die. Today it often shows up as logical **constraints** around a learned model, for example "an insulin dose must never exceed X".

**Discuss:** Why is a hard constraint around a learned model safer than a learned rule?

**Do:** Name one place where you would want a hard rule even with a very good model.

<details><summary>Speaker notes</summary>

Take a few answers to the Discuss. Prompt them to think about what a model cannot promise. Ask them to suggest cases from medicine, driving or finance for the Do. Use the insulin example if they are slow to start.

</details>

## Whose Knowledge?

A rule base is a frozen point of view. MYCIN encoded 1970s Stanford treatment norms. A loan-approval rule set encodes its authors' ideas of "creditworthiness".

1. **Provenance:** who wrote the rules (or labeled the data), and what did they not know?
2. **Contestability:** an `IF-THEN` rule can be inspected and appealed. We will want to recover that property when we reach neural networks and explainable AI.

$KB \models \alpha$ means:

[( )] $\alpha$ can be proven in fewer than $2^n$ steps.
[(X)] every possible world satisfying the KB also satisfies $\alpha$.
[( )] $\alpha$ is true in at least one world satisfying the KB.
[( )] the KB contains $\alpha$ verbatim.

In the forward-chaining example, why can the algorithm safely stop when a full pass fires no new rules?

[(X)] The known-fact set only grows, so a pass with no additions means a fixpoint: no future pass can differ.
[( )] All queries have been answered.
[( )] Horn clauses expire after one use.
[( )] The rules are removed as they fire.

**Discuss:** Choose a policy you know well, such as a syllabus rule, a return policy or a dorm policy. Write it as 3 to 5 formal rules, then find an edge case where the rules and the *intent* disagree. What does that teach you about deploying rule-based AI?

**Do:** Write your rules and edge case on the board, and trade with another team.

**You've succeeded when** the other team can find your edge case by chaining the rules.

<details><summary>Speaker notes</summary>

This is the exit question. Edge cases are where the frozen point of view shows. We will return to it when we talk about explainability.

</details>

## Reflection

Take five minutes and write one sentence for each of these.

- **Personal.** What idea from today changed how you think about a rule-based system you use every day?
- **Technical.** What is one question you still have about entailment and forward chaining?
- **Societal.** Who benefits and who is affected by an expert system that still makes decisions?

**Do:** Post your three sentences in the team chat before you leave.

<details><summary>Speaker notes</summary>

Collect the personal line informally. The point is that the technical work connects to a system they already use and to a decision that lands on someone else.

</details>
