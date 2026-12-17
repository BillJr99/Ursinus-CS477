---
layout: assignment
permalink: Assignments/AIByHand1
title: "Written Assignment: AI By Hand - Part 1"

info:
  points: 100
  submission: "Please submit all files as a ZIP file on the Course Learning Management System."
  goals:
    - Practice manual calculations of fundamental AI algorithms.
    - Reinforce conceptual understanding of search, logic, and probabilistic reasoning through worked examples.
    - Translate hand-computed procedures into Python code to verify correctness.
  first_draft:
    description: "A short first draft, scored 1 to 3 in each category. Submit it by its due date and use the feedback in your final draft."
    rubric:
      - description: "Problems I and II worked by hand"
        one: "Neither problem is started by hand."
        two: "One problem is worked by hand, or both are started with steps missing."
        three: "Both problems are worked by hand with every step shown."
      - description: "Code started for the first problems"
        one: "No code yet."
        two: "Code for one problem runs but is not compared with the hand result."
        three: "Code for the first problems runs and is compared with the hand results."
      - description: "Questions for feedback"
        one: "No questions or notes."
        two: "A question or blocker is described, but not what you tried."
        three: "Specific questions about what is hard, with what you already tried."
      - description: "Submitted on time"
        one: "Submitted more than 2 days after the first-draft due date, or not at all."
        two: "Submitted 1 to 2 days after the first-draft due date."
        three: "Submitted by the first-draft due date."
      - description: "Documentation"
        one: "No comments or notes on what runs."
        two: "Some comments or notes, but a reader cannot tell how to run the draft."
        three: "Comments on the main steps and a short note saying what works, what does not, and how to run it."
      - description: "Files and organization"
        one: "Draft files are missing, scattered, or mixed with junk (checkpoints, caches, old copies)."
        two: "The draft files are there but loose, out of order, or with a few stray files."
        three: "One tidy submission with only the draft files, in the same order as the assignment's stages."
      - description: "Naming"
        one: "Draft files have default names (Untitled.ipynb, IMG_0042.jpg), and the file or function names the assignment specifies are not used."
        two: "Draft names are mostly clear, but the names the assignment specifies are not followed everywhere, or the naming style changes from file to file."
        three: "The names the assignment specifies are followed, and any other names are clear and use one convention throughout."
  rubric:
    - weight: 7
      description: "Problem I: worked by hand"
      preemerging: "Problem I by hand: the setup and a first step are shown, but fewer than half of the steps."
      beginning: "Problem I by hand: most steps are shown, with one or two errors that carry through to the answer."
      progressing: "Problem I by hand: every step is shown and the final answer is correct, with one small slip in an intermediate value."
      proficient: "Problem I by hand: every step is shown and labeled, every intermediate value is correct, and the final answer is clearly marked."
    - weight: 6
      description: "Problem I: Python code that verifies the hand result"
      preemerging: "Your code for the Problem I code is incomplete or does not run."
      beginning: "Your code for the Problem I code runs but gives wrong results when checked against your hand-computed values for Problem I, or you hardcoded the answer."
      progressing: "Your code for the Problem I code runs and gives correct results when checked against your hand-computed values for Problem I, with one small defect or missing check."
      proficient: "Your code for the Problem I code runs and gives correct results when checked against your hand-computed values for Problem I, and your submission shows how you verified it."
    - weight: 7
      description: "Problem II: worked by hand"
      preemerging: "Problem II by hand: the setup and a first step are shown, but fewer than half of the steps."
      beginning: "Problem II by hand: most steps are shown, with one or two errors that carry through to the answer."
      progressing: "Problem II by hand: every step is shown and the final answer is correct, with one small slip in an intermediate value."
      proficient: "Problem II by hand: every step is shown and labeled, every intermediate value is correct, and the final answer is clearly marked."
    - weight: 6
      description: "Problem II: Python code that verifies the hand result"
      preemerging: "Your code for the Problem II code is incomplete or does not run."
      beginning: "Your code for the Problem II code runs but gives wrong results when checked against your hand-computed values for Problem II, or you hardcoded the answer."
      progressing: "Your code for the Problem II code runs and gives correct results when checked against your hand-computed values for Problem II, with one small defect or missing check."
      proficient: "Your code for the Problem II code runs and gives correct results when checked against your hand-computed values for Problem II, and your submission shows how you verified it."
    - weight: 7
      description: "Problem III: worked by hand"
      preemerging: "Problem III by hand: the setup and a first step are shown, but fewer than half of the steps."
      beginning: "Problem III by hand: most steps are shown, with one or two errors that carry through to the answer."
      progressing: "Problem III by hand: every step is shown and the final answer is correct, with one small slip in an intermediate value."
      proficient: "Problem III by hand: every step is shown and labeled, every intermediate value is correct, and the final answer is clearly marked."
    - weight: 6
      description: "Problem III: Python code that verifies the hand result"
      preemerging: "Your code for the Problem III code is incomplete or does not run."
      beginning: "Your code for the Problem III code runs but gives wrong results when checked against your hand-computed values for Problem III, or you hardcoded the answer."
      progressing: "Your code for the Problem III code runs and gives correct results when checked against your hand-computed values for Problem III, with one small defect or missing check."
      proficient: "Your code for the Problem III code runs and gives correct results when checked against your hand-computed values for Problem III, and your submission shows how you verified it."
    - weight: 7
      description: "Problem IV: worked by hand"
      preemerging: "Problem IV by hand: the setup and a first step are shown, but fewer than half of the steps."
      beginning: "Problem IV by hand: most steps are shown, with one or two errors that carry through to the answer."
      progressing: "Problem IV by hand: every step is shown and the final answer is correct, with one small slip in an intermediate value."
      proficient: "Problem IV by hand: every step is shown and labeled, every intermediate value is correct, and the final answer is clearly marked."
    - weight: 6
      description: "Problem IV: Python code that verifies the hand result"
      preemerging: "Your code for the Problem IV code is incomplete or does not run."
      beginning: "Your code for the Problem IV code runs but gives wrong results when checked against your hand-computed values for Problem IV, or you hardcoded the answer."
      progressing: "Your code for the Problem IV code runs and gives correct results when checked against your hand-computed values for Problem IV, with one small defect or missing check."
      proficient: "Your code for the Problem IV code runs and gives correct results when checked against your hand-computed values for Problem IV, and your submission shows how you verified it."
    - weight: 4
      description: "Report: introduction and overview of the exercises"
      preemerging: "Your submission gives your report's introduction only in part, and it is missing what each of Problems I to IV covers."
      beginning: "Your submission gives your report's introduction, but it is unclear or incorrect on what each of Problems I to IV covers."
      progressing: "Your submission gives your report's introduction with what each of Problems I to IV covers, with one small gap."
      proficient: "Your submission gives your report's introduction with what each of Problems I to IV covers, and you say why you chose it."
    - weight: 4
      description: "Report: walkthrough of each problem (I to IV)"
      preemerging: "Your submission gives your report's walkthrough only in part, and it is missing an explanation of what you did and why it works for every problem."
      beginning: "Your submission gives your report's walkthrough, but it is unclear or incorrect on an explanation of what you did and why it works for every problem."
      progressing: "Your submission gives your report's walkthrough with an explanation of what you did and why it works for every problem, with one small gap."
      proficient: "Your submission gives your report's walkthrough with an explanation of what you did and why it works for every problem, and you say why you chose it."
    - weight: 4
      description: "Report: verification comparing hand and code outputs"
      preemerging: "Your discussion of your discussion of the verification section (hand values next to code values, with any difference explained) is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the verification section (hand values next to code values, with any difference explained) describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the verification section (hand values next to code values, with any difference explained) cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the verification section (hand values next to code values, with any difference explained) cites specific results, explains the cause, and says what you would change or test next."
    - weight: 4
      description: "Report: reflection on what the exercises show about AI algorithms at a low level"
      preemerging: "Your discussion of your discussion of the reflection, drawing on the Reflection Prompts is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the reflection, drawing on the Reflection Prompts describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the reflection, drawing on the Reflection Prompts cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the reflection, drawing on the Reflection Prompts cites specific results, explains the cause, and says what you would change or test next."
    - weight: 3
      description: "Submitted on time"
      preemerging: "Submitted 6 to 10 days after the due date."
      beginning: "Submitted 3 to 5 days after the due date."
      progressing: "Submitted 1 to 2 days after the due date."
      proficient: "Submitted by the due date. (The 10% per day late penalty and the 10 day closing date in the syllabus are applied separately.)"
    - weight: 3
      description: "Submission logistics"
      preemerging: "Submitted in the wrong place or format, or split across several submissions, so the grader has to ask for it."
      beginning: "Submitted in the right place, but with the wrong file type, more than one submission, or links that do not open."
      progressing: "Submitted once in the right place with the right file types, with one broken link or stray file."
      proficient: "One submission, as one ZIP file on the course LMS, correct file types, and every link opens."
    - weight: 4
      description: "Documentation"
      preemerging: "Almost no comments or notes, and a reader cannot tell how to run your work."
      beginning: "Some comments or notes, but a reader cannot tell which code file and which scan belongs to which problem."
      progressing: "Each code file has comments naming the problem it checks, and the report explains each problem and how to run the code, with one gap."
      proficient: "Each code file has comments naming the problem it checks, and the report explains each problem and how to run the code, and a reader can run it from the instructions alone."
    - weight: 3
      description: "All required files included"
      preemerging: "More than half of the items in What to Turn In are missing."
      beginning: "One or two required items are missing, empty, or will not open."
      progressing: "Every required item is present and opens, but one is incomplete."
      proficient: "Every item in What to Turn In is present, opens, and is complete: the handwritten solutions for Problems I to IV (scans or photos), the Python code, and the written report (PDF or Markdown)."
    - weight: 3
      description: "Nothing extraneous"
      preemerging: "The submission includes build output, a virtual environment, large data files, a secret, or several old copies."
      beginning: "The submission includes several stray items (.DS_Store, __pycache__, .ipynb_checkpoints, duplicate or old versions)."
      progressing: "One or two stray files that do not affect the work."
      proficient: "Only the required items: no checkpoints, caches, virtual environments, data dumps, old copies or secrets."
    - weight: 3
      description: "Organization"
      preemerging: "Scans, code and report are mixed in one folder, or the scans are out of order or unreadable."
      beginning: "Some structure, but the order is hard to follow or the layout changes from section to section."
      progressing: "A clear structure with one inconsistency."
      proficient: "The ZIP has clear folders or prefixes for the hand work, the code and the report, with Problems I to IV in order, and every scan is upright and readable."
    - weight: 3
      description: "Naming"
      preemerging: "Files and code have default or unclear names (Untitled.ipynb, final2.py, x1), and the names the assignment specifies are not used."
      beginning: "Some names are clear or follow the assignment, but others are generic, or the naming style is inconsistent."
      progressing: "The names the assignment specifies are followed, and any other names are clear and use one convention throughout, with one exception."
      proficient: "The names the assignment specifies are followed, and any other names are clear and use one convention throughout. No particular convention is required."
    - weight: 10
      description: "Use of first-draft feedback"
      preemerging: "No sign that the first-draft feedback was read, and the revision does not mention it."
      beginning: "The feedback is mentioned, but the revision changes little."
      progressing: "The revision changes things in response to the feedback, and a short note says what changed and why."
      proficient: "The revision responds to the feedback throughout, and a short reflection says what changed, what did not, and why."
tags:
  - ai
---

## Assignment: AI By Hand - Part 1

In this assignment, you will complete **Problems I through Part IV** of the *AI by Hand* exercises. These activities emphasize working through algorithms both **by hand** and **in code**, ensuring that you gain a deep understanding of the mechanics underlying core AI techniques.

### Instructions

1. Download and review the full *AI by Hand - Vol 1* book here:  
   [AI by Hand - Vol 1 (Scribd)](https://www.scribd.com/document/726922630/AI-by-Hand-Vol-1)

2. Complete the following specific parts from the text (linked below):
   - [Problem I](https://lnkd.in/gbsADceh)
   - [Problem II](https://lnkd.in/gd6pwcKm)
   - [Problem III](https://lnkd.in/gWdyydnd)
   - [Problem IV](https://lnkd.in/gwES9nhp)

3. For each problem:
   - **By hand**: Work through the computations step-by-step. Show all of your work.
   - **In code (Python recommended)**: Implement the same procedure in code to verify your manual results.
   - **Write-up**: Provide a clear, structured explanation of what you did, why it works, and what you learned.

4. Your submission should include:
   - Scans or photos of handwritten work.
   - Python code implementations (in a notebook or text file).
   - A written report (about 1–2 pages) summarizing your process and insights.

---

## What to Turn In

- **Handwritten Solutions** (scanned or photographed).  
- **Code Implementation** (Python).  
- **Written Report** (PDF or Markdown):
  - Introduction (overview of what the exercises covered).
  - Detailed walkthrough of each problem (I–IV).
  - Verification results comparing hand and code outputs.
  - Reflection on what these exercises reveal about how AI algorithms function at a low level.

---

## Submission Instructions

- Submit your report (PDF or Markdown) and all supporting files (images, code) as a ZIP file.
- Submit the ZIP file on the course Learning Management System (Canvas). This page requires no particular names, so name the files inside it clearly (for example by problem and kind) and use the same naming convention throughout.
- Leave out virtual environments, `__pycache__`, `.ipynb_checkpoints`, and OS and IDE files (`.DS_Store`, `.idea`, `.vscode`). If you submit a Git repository, add a `.gitignore` for them.

---

## Reflection Prompts

- What was the most surprising aspect of manually computing these algorithms?
- Did implementing the code help you understand the mathematical steps better? Why or why not?
- How might doing small-scale hand calculations inform your understanding of large-scale AI models like Transformers?
- How can manually simulating AI systems help us think about **fairness, bias, and transparency** in large-scale models?

---

## Resources

- Full *AI by Hand* book: [AI by Hand - Vol 1](https://www.scribd.com/document/726922630/AI-by-Hand-Vol-1)
- Individual parts for this assignment:
  - [Problem I](https://lnkd.in/gbsADceh)
  - [Problem II](https://lnkd.in/gd6pwcKm)
  - [Problem III](https://lnkd.in/gWdyydnd)
  - [Problem IV](https://lnkd.in/gwES9nhp)
