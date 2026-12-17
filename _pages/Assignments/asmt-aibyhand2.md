---
layout: assignment
permalink: Assignments/AIByHand2
title: "Written Assignment: AI By Hand - Part 2"

info:
  points: 100
  submission: "Please submit all files as a ZIP file on the Course Learning Management System."
  purpose: "This assignment strengthens your command of the algorithms behind modern AI by working them out by hand before trusting a library to do them for you. Tracing search, optimization, probability, and reasoning procedures on paper — and then validating each trace in code — builds the step-by-step mechanical understanding you will need to debug, explain, and critique AI systems throughout the rest of the course and beyond."
  tasks:
    - Complete Problems 2, 5, 7, 8, 10, 11, 12, and 13 from AI by Hand Vol. 1 by hand, showing every intermediate step.
    - Implement each hand-solved exercise in Python and confirm that the program reproduces your manual results.
    - Write a short synthesis connecting the hand calculations, the code, and the computational and ethical implications of running these algorithms at scale.
  goals:
    - Deepen understanding of advanced AI algorithms through manual derivations.
    - Practice step-by-step reasoning with more complex problem scenarios (search, optimization, probability, and reasoning).
    - Implement hand-solved exercises in Python to validate correctness.
    - Reflect on computational, ethical, and societal implications of these algorithms at scale.
  first_draft:
    description: "A short first draft, scored 1 to 3 in each category. Submit it by its due date and use the feedback in your final draft."
    rubric:
      - description: "Problems worked by hand so far"
        one: "No problem is worked by hand."
        two: "A few problems are started by hand, with steps missing."
        three: "At least half of the problems are worked by hand with every step shown."
      - description: "Main claim and approach of the report"
        one: "No report text yet."
        two: "An outline of the report, but no claims about what the problems show."
        three: "A draft introduction and a main claim about what the hand computations show."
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
    - weight: 5
      description: "Problem 2: derivation by hand and a Python implementation that verifies it"
      preemerging: "Problem 2 (hand derivation and code check): the setup and a first step are shown, but fewer than half of the steps."
      beginning: "Problem 2 (hand derivation and code check): most steps are shown, with one or two errors that carry through to the answer."
      progressing: "Problem 2 (hand derivation and code check): every step is shown and the final answer is correct, with one small slip in an intermediate value."
      proficient: "Problem 2 (hand derivation and code check): every step is shown and labeled, every intermediate value is correct, and the final answer is clearly marked."
    - weight: 5
      description: "Problem 5: derivation by hand and a Python implementation that verifies it"
      preemerging: "Problem 5 (hand derivation and code check): the setup and a first step are shown, but fewer than half of the steps."
      beginning: "Problem 5 (hand derivation and code check): most steps are shown, with one or two errors that carry through to the answer."
      progressing: "Problem 5 (hand derivation and code check): every step is shown and the final answer is correct, with one small slip in an intermediate value."
      proficient: "Problem 5 (hand derivation and code check): every step is shown and labeled, every intermediate value is correct, and the final answer is clearly marked."
    - weight: 5
      description: "Problem 7: derivation by hand and a Python implementation that verifies it"
      preemerging: "Problem 7 (hand derivation and code check): the setup and a first step are shown, but fewer than half of the steps."
      beginning: "Problem 7 (hand derivation and code check): most steps are shown, with one or two errors that carry through to the answer."
      progressing: "Problem 7 (hand derivation and code check): every step is shown and the final answer is correct, with one small slip in an intermediate value."
      proficient: "Problem 7 (hand derivation and code check): every step is shown and labeled, every intermediate value is correct, and the final answer is clearly marked."
    - weight: 5
      description: "Problem 8: derivation by hand and a Python implementation that verifies it"
      preemerging: "Problem 8 (hand derivation and code check): the setup and a first step are shown, but fewer than half of the steps."
      beginning: "Problem 8 (hand derivation and code check): most steps are shown, with one or two errors that carry through to the answer."
      progressing: "Problem 8 (hand derivation and code check): every step is shown and the final answer is correct, with one small slip in an intermediate value."
      proficient: "Problem 8 (hand derivation and code check): every step is shown and labeled, every intermediate value is correct, and the final answer is clearly marked."
    - weight: 5
      description: "Problem 10: derivation by hand and a Python implementation that verifies it"
      preemerging: "Problem 10 (hand derivation and code check): the setup and a first step are shown, but fewer than half of the steps."
      beginning: "Problem 10 (hand derivation and code check): most steps are shown, with one or two errors that carry through to the answer."
      progressing: "Problem 10 (hand derivation and code check): every step is shown and the final answer is correct, with one small slip in an intermediate value."
      proficient: "Problem 10 (hand derivation and code check): every step is shown and labeled, every intermediate value is correct, and the final answer is clearly marked."
    - weight: 5
      description: "Problem 11: derivation by hand and a Python implementation that verifies it"
      preemerging: "Problem 11 (hand derivation and code check): the setup and a first step are shown, but fewer than half of the steps."
      beginning: "Problem 11 (hand derivation and code check): most steps are shown, with one or two errors that carry through to the answer."
      progressing: "Problem 11 (hand derivation and code check): every step is shown and the final answer is correct, with one small slip in an intermediate value."
      proficient: "Problem 11 (hand derivation and code check): every step is shown and labeled, every intermediate value is correct, and the final answer is clearly marked."
    - weight: 5
      description: "Problem 12: derivation by hand and a Python implementation that verifies it"
      preemerging: "Problem 12 (hand derivation and code check): the setup and a first step are shown, but fewer than half of the steps."
      beginning: "Problem 12 (hand derivation and code check): most steps are shown, with one or two errors that carry through to the answer."
      progressing: "Problem 12 (hand derivation and code check): every step is shown and the final answer is correct, with one small slip in an intermediate value."
      proficient: "Problem 12 (hand derivation and code check): every step is shown and labeled, every intermediate value is correct, and the final answer is clearly marked."
    - weight: 5
      description: "Problem 13: derivation by hand and a Python implementation that verifies it"
      preemerging: "Problem 13 (hand derivation and code check): the setup and a first step are shown, but fewer than half of the steps."
      beginning: "Problem 13 (hand derivation and code check): most steps are shown, with one or two errors that carry through to the answer."
      progressing: "Problem 13 (hand derivation and code check): every step is shown and the final answer is correct, with one small slip in an intermediate value."
      proficient: "Problem 13 (hand derivation and code check): every step is shown and labeled, every intermediate value is correct, and the final answer is clearly marked."
    - weight: 8
      description: "Code: one notebook or code file reproduces all eight problems"
      preemerging: "Your code for the notebook or code file is incomplete or does not run."
      beginning: "Your code for the notebook or code file runs but gives wrong results when checked against the hand results for all eight problems, running from top to bottom, or you hardcoded the answer."
      progressing: "Your code for the notebook or code file runs and gives correct results when checked against the hand results for all eight problems, running from top to bottom, with one small defect or missing check."
      proficient: "Your code for the notebook or code file runs and gives correct results when checked against the hand results for all eight problems, running from top to bottom, and your submission shows how you verified it."
    - weight: 4
      description: "Report: introduction and overview of the problems"
      preemerging: "Your submission gives your report's introduction only in part, and it is missing what each of the eight problems covers."
      beginning: "Your submission gives your report's introduction, but it is unclear or incorrect on what each of the eight problems covers."
      progressing: "Your submission gives your report's introduction with what each of the eight problems covers, with one small gap."
      proficient: "Your submission gives your report's introduction with what each of the eight problems covers, and you say why you chose it."
    - weight: 5
      description: "Report: step-by-step derivations and explanations"
      preemerging: "Your submission gives your report's derivations only in part, and it is missing a narrative linking each hand computation to its implementation."
      beginning: "Your submission gives your report's derivations, but it is unclear or incorrect on a narrative linking each hand computation to its implementation."
      progressing: "Your submission gives your report's derivations with a narrative linking each hand computation to its implementation, with one small gap."
      proficient: "Your submission gives your report's derivations with a narrative linking each hand computation to its implementation, and you say why you chose it."
    - weight: 5
      description: "Report: verification with code outputs"
      preemerging: "Your discussion of your discussion of the verification section (hand values next to code outputs) is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the verification section (hand values next to code outputs) describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the verification section (hand values next to code outputs) cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the verification section (hand values next to code outputs) cites specific results, explains the cause, and says what you would change or test next."
    - weight: 6
      description: "Report: reflection on computational trade-offs and ethical considerations"
      preemerging: "Your discussion of your discussion of the reflection on computational trade-offs and ethics, with scaling to real systems, resource use and sustainability is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the reflection on computational trade-offs and ethics, with scaling to real systems, resource use and sustainability describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the reflection on computational trade-offs and ethics, with scaling to real systems, resource use and sustainability cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the reflection on computational trade-offs and ethics, with scaling to real systems, resource use and sustainability cites specific results, explains the cause, and says what you would change or test next."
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
      progressing: "The notebook or code file has comments naming the problem each cell checks, and the report explains each derivation and how to run the code, with one gap."
      proficient: "The notebook or code file has comments naming the problem each cell checks, and the report explains each derivation and how to run the code, and a reader can run it from the instructions alone."
    - weight: 3
      description: "All required files included"
      preemerging: "More than half of the items in What to Turn In are missing."
      beginning: "One or two required items are missing, empty, or will not open."
      progressing: "Every required item is present and opens, but one is incomplete."
      proficient: "Every item in What to Turn In is present, opens, and is complete: the handwritten solutions for Problems 2, 5, 7, 8, 10, 11, 12 and 13 (scans or photos), the Python notebook or code file, and the written report (1 to 2 pages)."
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
      proficient: "The ZIP has clear folders or prefixes for the hand work, the code and the report, with Problems 2, 5, 7, 8, 10, 11, 12 and 13 in order, and every scan is upright and readable."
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

## Assignment: AI By Hand - Part 2

In this assignment, you will complete **Problems 2, 5, 7, 8, 10, 11, 12, and 13** of the *AI by Hand* exercises. This set focuses on **more advanced AI concepts**, requiring both manual derivation and implementation in code.

### Instructions

1. Download and review the full *AI by Hand - Vol 1* book here:  
   [AI by Hand - Vol 1 (Scribd)](https://www.scribd.com/document/726922630/AI-by-Hand-Vol-1)

2. Complete the following specific parts from the text (linked below):
   - [Problem 2](https://lnkd.in/gDANw4iH)  
   - [Problem 5](https://lnkd.in/gwe69_84)  
   - [Problem 7](https://lnkd.in/gsiU2uc2)  
   - [Problem 8](https://lnkd.in/g39jcD7j)  
   - [Problem 10](https://lnkd.in/gyKzNGDy)  
   - [Problem 11](https://lnkd.in/gDW8Um4W)  
   - [Problem 12](https://lnkd.in/g4KHF-Hd)  
   - [Problem 13](https://lnkd.in/g2rM9iV2)

3. For each problem:
   - **By hand**: Work through all derivations and computations step-by-step. Show your complete work (e.g., calculations, intermediate steps, hand-written notes).
   - **In code (Python recommended)**: Implement the algorithms or calculations in Python to verify correctness and provide additional insights.
   - **Write-up**: Provide a narrative that explains your process, highlights connections between hand-computation and implementation, and reflects on what you learned.

## What to Turn In

Your final submission includes:

- Scans or photographs of your **handwritten solutions**.
- A **Python notebook or code file** reproducing the exercises.
- A **written report (1–2 pages)** containing:
  - Introduction and overview of these Problems.
  - Step-by-step derivations and explanations.
  - Verification with code outputs.
  - Reflection on computational trade-offs and ethical considerations in AI.

Submit all files as one ZIP file on the course Learning Management System (Canvas). This page requires no particular names, so name the files inside it clearly (for example by problem and kind) and use the same naming convention throughout. Leave out virtual environments, `__pycache__`, `.ipynb_checkpoints`, and OS and IDE files (`.DS_Store`, `.idea`, `.vscode`). If you submit a Git repository, add a `.gitignore` for them.

---

## Reflection Prompts

- Which exercise did you find most challenging to complete by hand, and why?  
- Did coding the exercises help reveal subtleties that were harder to see on paper?  
- How do these small-scale hand exercises relate to large-scale AI architectures like **Transformers**?  
- What ethical issues emerge when the techniques are scaled up in real-world applications?  
- How do resource usage and sustainability concerns influence the practicality of large-scale AI?

---

## Resources

- Full *AI by Hand* book: [AI by Hand - Vol 1](https://www.scribd.com/document/726922630/AI-by-Hand-Vol-1)
- Individual parts for this assignment:
  - [Part 2](https://lnkd.in/gDANw4iH)
  - [Part 5](https://lnkd.in/gwe69_84)
  - [Part 7](https://lnkd.in/gsiU2uc2)
  - [Part 8](https://lnkd.in/g39jcD7j)
  - [Part 10](https://lnkd.in/gyKzNGDy)
  - [Part 11](https://lnkd.in/gDW8Um4W)
  - [Part 12](https://lnkd.in/g4KHF-Hd)
  - [Part 13](https://lnkd.in/g2rM9iV2)
