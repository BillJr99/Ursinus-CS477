---
layout: assignment
permalink: Assignments/AIByHand1
title: "Written Assignment: AI By Hand - Part 1"

info:
  points: 100
  purpose: "To see how search, logic and probability algorithms really work by doing them on paper first, and then to check each one with a short Python program."
  tilt:
    task: "Work four AI by Hand problems on paper, write Python that reproduces each one, and report what you learned."
    criteria: "I look for every step shown, code that computes the answer instead of copying it, a comparison of hand and code values, and a report that explains why each method works."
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
        one: "Submitted two or more days late, or not at all."
        two: "Submitted up to one day late."
        three: "Submitted on or before the due date and time."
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
      preemerging: "Problem I code is incomplete or does not run."
      beginning: "Problem I code runs but its results do not agree with your hand values, or the answer is hardcoded."
      progressing: "Problem I code runs and its results agree with your hand values, with one small defect or missing check."
      proficient: "Problem I code runs, its results agree with your hand values, and your submission shows how you verified it."
    - weight: 7
      description: "Problem II: worked by hand"
      preemerging: "Problem II by hand: the setup and a first step are shown, but fewer than half of the steps."
      beginning: "Problem II by hand: most steps are shown, with one or two errors that carry through to the answer."
      progressing: "Problem II by hand: every step is shown and the final answer is correct, with one small slip in an intermediate value."
      proficient: "Problem II by hand: every step is shown and labeled, every intermediate value is correct, and the final answer is clearly marked."
    - weight: 6
      description: "Problem II: Python code that verifies the hand result"
      preemerging: "Problem II code is incomplete or does not run."
      beginning: "Problem II code runs but its results do not agree with your hand values, or the answer is hardcoded."
      progressing: "Problem II code runs and its results agree with your hand values, with one small defect or missing check."
      proficient: "Problem II code runs, its results agree with your hand values, and your submission shows how you verified it."
    - weight: 7
      description: "Problem III: worked by hand"
      preemerging: "Problem III by hand: the setup and a first step are shown, but fewer than half of the steps."
      beginning: "Problem III by hand: most steps are shown, with one or two errors that carry through to the answer."
      progressing: "Problem III by hand: every step is shown and the final answer is correct, with one small slip in an intermediate value."
      proficient: "Problem III by hand: every step is shown and labeled, every intermediate value is correct, and the final answer is clearly marked."
    - weight: 6
      description: "Problem III: Python code that verifies the hand result"
      preemerging: "Problem III code is incomplete or does not run."
      beginning: "Problem III code runs but its results do not agree with your hand values, or the answer is hardcoded."
      progressing: "Problem III code runs and its results agree with your hand values, with one small defect or missing check."
      proficient: "Problem III code runs, its results agree with your hand values, and your submission shows how you verified it."
    - weight: 7
      description: "Problem IV: worked by hand"
      preemerging: "Problem IV by hand: the setup and a first step are shown, but fewer than half of the steps."
      beginning: "Problem IV by hand: most steps are shown, with one or two errors that carry through to the answer."
      progressing: "Problem IV by hand: every step is shown and the final answer is correct, with one small slip in an intermediate value."
      proficient: "Problem IV by hand: every step is shown and labeled, every intermediate value is correct, and the final answer is clearly marked."
    - weight: 6
      description: "Problem IV: Python code that verifies the hand result"
      preemerging: "Problem IV code is incomplete or does not run."
      beginning: "Problem IV code runs but its results do not agree with your hand values, or the answer is hardcoded."
      progressing: "Problem IV code runs and its results agree with your hand values, with one small defect or missing check."
      proficient: "Problem IV code runs, its results agree with your hand values, and your submission shows how you verified it."
    - weight: 4
      description: "Report: introduction and overview of the exercises"
      preemerging: "The introduction is partial and does not say what each of Problems I to IV covers."
      beginning: "The introduction is there but unclear or wrong about what each problem covers."
      progressing: "The introduction says what each of Problems I to IV covers, with one small gap."
      proficient: "The introduction says what each of Problems I to IV covers and why you approached them as you did."
    - weight: 4
      description: "Report: walkthrough of each problem (I to IV)"
      preemerging: "The walkthrough is partial and does not explain what you did and why it works for each problem."
      beginning: "The walkthrough covers every problem but is unclear or wrong about what you did and why it works."
      progressing: "The walkthrough explains what you did and why it works for every problem, with one small gap."
      proficient: "The walkthrough explains what you did and why it works for every problem, in your own words."
    - weight: 4
      description: "Report: verification comparing hand and code outputs"
      preemerging: "Your verification section (hand values next to code values, with any difference explained) is a sentence or two with no evidence from your own results."
      beginning: "Your verification section (hand values next to code values, with any difference explained) describes your results but does not tie them to a plot, table or number from your run."
      progressing: "Your verification section (hand values next to code values, with any difference explained) cites specific numbers or plots from your run and explains the cause."
      proficient: "Your verification section (hand values next to code values, with any difference explained) cites specific results, explains the cause, and says what you would change or test next."
    - weight: 4
      description: "Report: reflection on what the exercises show about AI algorithms at a low level"
      preemerging: "Your reflection, drawing on the Reflection questions, is a sentence or two with no evidence from your own results."
      beginning: "Your reflection, drawing on the Reflection questions, describes your results but does not tie them to a plot, table or number from your run."
      progressing: "Your reflection, drawing on the Reflection questions, cites specific numbers or plots from your run and explains the cause."
      proficient: "Your reflection, drawing on the Reflection questions, cites specific results, explains the cause, and says what you would change or test next."
    - weight: 5
      description: "Submitted on time"
      preemerging: "Not submitted before it closes, 10 days after the due date."
      beginning: "Submitted two or more days late, before it closes. The 10% per day late penalty also applies."
      progressing: "Submitted up to one day late. The 10% late penalty also applies."
      proficient: "Submitted on or before the due date and time."
    - weight: 3
      description: "Submission logistics"
      preemerging: "Submitted in the wrong place or format, or split across several submissions, so the grader has to ask for it."
      beginning: "Submitted in the right place, but with the wrong file type, more than one submission, or links that do not open."
      progressing: "Submitted once in the right place with the right file types, with one broken link or stray file."
      proficient: "One submission, as one ZIP file on Canvas, with the right file types, and every link opens."
    - weight: 4
      description: "Documented"
      preemerging: "Almost no comments or notes, and a reader cannot tell how to run your work."
      beginning: "Some comments or notes, but a reader cannot tell which code file and which scan belong to which problem."
      progressing: "Each code file has comments naming the problem it checks, and the report explains each problem and how to run the code, with one gap."
      proficient: "Each code file has comments naming the problem it checks, the report explains each problem, and a reader can run the code from the instructions alone."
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
      description: "Well organized"
      preemerging: "Scans, code and report are mixed in one folder, or the scans are out of order or unreadable."
      beginning: "Some structure, but the order is hard to follow or the layout changes from section to section."
      progressing: "A clear structure with one inconsistency."
      proficient: "The ZIP has clear folders or prefixes for the hand work, the code and the report, with Problems I to IV in order, and every scan is upright and readable."
    - weight: 3
      description: "Properly named"
      preemerging: "Files have default or unclear names (Untitled.ipynb, final2.py, scan1.jpg), with nothing to say whose work it is or which problem."
      beginning: "Some names are clear, but others are generic, or the naming style changes from file to file."
      progressing: "Names say whose work it is, which assignment and which problem, and follow one convention, with one exception."
      proficient: "Every file name says whose work it is and which assignment (and which problem, for scans and code), and follows the same convention as your other files for the course. No particular convention is required."
    - weight: 8
      description: "Use of the feedback on your first draft"
      preemerging: "No sign that the first-draft feedback was read, and the revision does not mention it."
      beginning: "The feedback is mentioned, but the revision changes little."
      progressing: "The revision changes things in response to the feedback, and a short note says what changed and why."
      proficient: "The revision responds to the feedback throughout, and a short reflection says what changed, what did not, and why."
tags:
  - ai
---

## What to Do

You will work four problems from the *AI by Hand* book twice: on paper, then in Python. The code checks the paper, and the paper explains the code.

1. Open [AI by Hand - Vol 1](https://www.scribd.com/document/726922630/AI-by-Hand-Vol-1) and find your problems: [Problem I](https://lnkd.in/gbsADceh), [Problem II](https://lnkd.in/gd6pwcKm), [Problem III](https://lnkd.in/gWdyydnd) and [Problem IV](https://lnkd.in/gwES9nhp).
2. Start with Problem I. Work it on paper, show every step, label each intermediate value, and mark the final answer.
3. Write Python that takes the same steps and prints the same intermediate values. The program has to compute the answer, so do not type the book's answer into it.
4. Print your hand values next to the code values. If they differ, find out why. Here is a pattern to start from:

   ```python
   import numpy as np

   hand = np.array([0.5, 0.25, 0.25])      # values copied from your paper work
   computed = np.array([0.5, 0.25, 0.25])  # values your program printed
   print("match:", np.allclose(hand, computed))
   ```

5. Repeat steps 2 to 4 for Problems II, III and IV.
6. Write a report of about 1 to 2 pages: an introduction (what each problem covers), a walkthrough (what you did and why it works), the verification, and a reflection on the questions below.
7. Submit a first draft by its due date with Problems I and II worked by hand and their code started.

## What to Turn In

Submit one ZIP file on Canvas. Name files so they say whose work they are and which problem they belong to, using the same convention as your other course files. This page requires no particular names.

1. Scans or photos of your handwritten work for Problems I to IV.
2. Your Python code (a notebook or a text file).
3. Your report (PDF or Markdown).

Leave out virtual environments, `__pycache__`, `.ipynb_checkpoints`, and OS and IDE files (`.DS_Store`, `.idea`, `.vscode`).

## How It Is Graded

The rubric has a hand row and a code row for each problem, four rows for the report, and rows for timing, files and first-draft feedback.

## Self-Check

- [ ] Every step of every problem is on paper, with the final answer marked.
- [ ] My code computes each answer, and I compared it with my hand values.
- [ ] The ZIP holds only the scans, the code and the report.

## Reflection

In your report, answer:

- What surprised you most about computing these algorithms by hand?
- Did writing the code help you understand the math? Why or why not?
- What might small hand calculations tell you about large models such as Transformers?
- How can simulating AI systems by hand help us think about fairness, bias and transparency?
