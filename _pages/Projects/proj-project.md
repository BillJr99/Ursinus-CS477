---
layout: assignment
permalink: Projects/Project
title: "Project: Final Project"

info:
  points: 100
  goals:
    - Design, implement, and evaluate a complete machine learning or AI project using appropriate methodologies.
    - Justify the rationale for algorithm choice, model architecture, hyperparameters, normalization, and regularization.
    - Analyze and interpret results through explainable AI techniques such as SHAP, LIME, or PCA.
    - Communicate the technical and ethical aspects of the model to a lay audience with transparency and clarity.
  purpose: "To bring together what you have learned: build a machine learning model on a dataset you choose, justify your choices, explain how it works to a lay audience, and reason about its ethics."
  tilt:
    task: "Propose a project, build and compare models on a dataset you choose, explain them with an explainability method, and present your work."
    criteria: "I look for choices you can justify with your own results, an explanation a non-technical listener can follow, and honest limits."
  concepts:
    - "Model selection and tuning requires reasoned justification based on data properties and task objectives."
    - "Normalization, regularization, and cross-validation are essential for generalization and fair performance evaluation."
    - "Explainable AI techniques help bridge the gap between model complexity and human interpretability."
    - "Effective communication of AI system behavior enhances trust and supports responsible deployment."
  tasks:
    - "Identify a dataset and define a meaningful prediction or classification problem."
    - "Select and justify an appropriate learning algorithm or model family (e.g., regression, tree-based, neural network)."
    - "Discuss preprocessing, feature engineering, normalization, and regularization choices and their rationale."
    - "Train, evaluate, and compare models using appropriate metrics and validation methods."
    - "Use explainability techniques (e.g., SHAP values, PCA, feature importance) to interpret and communicate your model."
    - "Prepare a technical report and presentation demonstrating the process, results, and implications."

  first_draft:
    description: "A short first draft, scored 1 to 3 in each category. Submit it by its due date and use the feedback in your final draft."
    rubric:
      - description: "Problem and scope"
        one: "The problem or the goal is unclear."
        two: "The problem is stated, but the scope is too big or too vague to finish."
        three: "A clear problem and a scope you can finish in the time left."
      - description: "Plan and milestones"
        one: "No plan for the remaining work."
        two: "A plan, but the steps or dates are missing."
        three: "Steps with dates and who does what, ready to check against."
      - description: "Evidence of progress"
        one: "No work to show yet."
        two: "Some work to show, but little of it supports the plan."
        three: "Work you can show that supports the plan, with what you learned so far."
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
    - weight: 3
      description: "Proposal: dataset, its source and ethical or bias considerations"
      preemerging: "The dataset section is missing the source and the ethical or bias considerations."
      beginning: "The dataset is described, but the source or the ethical and bias considerations are unclear or wrong."
      progressing: "The dataset, its source and the ethical and bias considerations are given, with one small gap."
      proficient: "The dataset, its source and the ethical and bias considerations are given, and you say why you chose it."
    - weight: 3
      description: "Proposal: problem, why it matters, preliminary model and features, and evaluation plan"
      preemerging: "The proposal is missing most of: the problem, why it matters, a preliminary model and features, and how you will evaluate and interpret results."
      beginning: "All four are present, but one is unclear or wrong."
      progressing: "All four are present and clear, with one small gap."
      proficient: "All four are present, clear, and fit on one page, and the plan can be tested with your data."
    - weight: 5
      description: "Exploratory data analysis and justified preprocessing"
      preemerging: "A sentence or two with no evidence from your results."
      beginning: "Describes your results but names no plot, table or number from your run."
      progressing: "Cites specific numbers or plots from your run and explains the cause."
      proficient: "Cites specific numbers or plots, explains the cause, and says what you would change or test next."
    - weight: 3
      description: "Normalization or standardization chosen and explained for your algorithm"
      preemerging: "No answer, or an answer that does not address the question."
      beginning: "A choice in a sentence with no reason."
      progressing: "A choice with a reason from the course material or your results."
      proficient: "A choice with a reason and an example or number from your own work."
    - weight: 6
      description: "Model selection and justification of the model form (linear, tree-based, neural network or other)"
      preemerging: "A sentence or two with no evidence from your results."
      beginning: "Describes your results but names no plot, table or number from your run."
      progressing: "Cites specific numbers or plots from your run and explains the cause."
      proficient: "Cites specific numbers or plots, explains the cause, and says what you would change or test next."
    - weight: 5
      description: "Hyperparameters and regularization to prevent overfitting"
      preemerging: "A sentence or two with no evidence from your results."
      beginning: "Describes your results but names no plot, table or number from your run."
      progressing: "Cites specific numbers or plots from your run and explains the cause."
      proficient: "Cites specific numbers or plots, explains the cause, and says what you would change or test next."
    - weight: 4
      description: "Validation splits or cross-validation"
      preemerging: "Incomplete or does not run."
      beginning: "Runs, but fails the leak check (evidence that no test data was used in training), or is hardcoded."
      progressing: "Runs and passes the leak check (evidence that no test data was used in training), with one small defect."
      proficient: "Runs, passes the leak check (evidence that no test data was used in training), and your notebook shows how you checked."
    - weight: 7
      description: "Explainability method applied (feature importance, partial dependence, SHAP, LIME or PCA)"
      preemerging: "Missing, or no axis labels or legend."
      beginning: "Labeled, but does not show which features drive predictions, with at least one technique applied correctly."
      progressing: "Labeled and shows which features drive predictions, with at least one technique applied correctly, with one unclear part."
      proficient: "Labeled, shows which features drive predictions, with at least one technique applied correctly, and your write-up refers to it."
    - weight: 5
      description: "Plain-language explanation of the model's predictions for a lay audience"
      preemerging: "No answer, or an answer that does not address the question."
      beginning: "A choice in a sentence with no reason."
      progressing: "A choice with a reason from the course material or your results."
      proficient: "A choice with a reason and an example or number from your own work."
    - weight: 3
      description: "Trust and responsible deployment"
      preemerging: "A sentence or two with no evidence from your results."
      beginning: "Describes your results but names no plot, table or number from your run."
      progressing: "Cites specific numbers or plots from your run and explains the cause."
      proficient: "Cites specific numbers or plots, explains the cause, and says what you would change or test next."
    - weight: 4
      description: "Evaluation metrics appropriate to the task (accuracy, F1, RMSE, AUC or others)"
      preemerging: "Incomplete or does not run."
      beginning: "Runs, but fails the baseline check (the right metric for your problem, compared with a baseline), or is hardcoded."
      progressing: "Runs and passes the baseline check (the right metric for your problem, compared with a baseline), with one small defect."
      proficient: "Runs, passes the baseline check (the right metric for your problem, compared with a baseline), and your notebook shows how you checked."
    - weight: 4
      description: "Comparison of multiple models or configurations"
      preemerging: "Missing, or no axis labels or legend."
      beginning: "Labeled, but does not show at least two models or configurations on the same split."
      progressing: "Labeled and shows at least two models or configurations on the same split, with one unclear part."
      proficient: "Labeled, shows at least two models or configurations on the same split, and your write-up refers to it."
    - weight: 4
      description: "Critical reflection on accuracy, interpretability and ethical trade-offs"
      preemerging: "A sentence or two with no evidence from your results."
      beginning: "Describes your results but names no plot, table or number from your run."
      progressing: "Cites specific numbers or plots from your run and explains the cause."
      proficient: "Cites specific numbers or plots, explains the cause, and says what you would change or test next."
    - weight: 7
      description: "10 minute presentation for a mixed technical and non-technical audience. If you present virtually, your overall project grade cannot exceed a B. If you do not present, it cannot exceed a C."
      preemerging: "No presentation, or it covers at most one of: the problem, your method, your results, and how you explain them."
      beginning: "It covers some of the four, but a non-technical listener could not follow it, or it runs well past 10 minutes."
      progressing: "It covers all four in about 10 minutes, but one part is unclear to a non-technical listener or has no plot, table or number from your run."
      proficient: "In 10 minutes or less it explains the problem, your method, your results (with plots, tables or numbers from your run) and how you explain them, in terms a non-technical listener can follow, and the slides are submitted as a PDF or PPTX."
    - weight: 5
      description: "Report covers data, modeling choices, evaluation and explainability in 3 to 5 pages"
      preemerging: "The report is missing most of its four sections (data, modeling choices, evaluation, explainability analysis), or is far outside 3 to 5 pages."
      beginning: "All four sections are there, but one is unclear or wrong."
      progressing: "All four sections are there in 3 to 5 pages, with one small gap."
      proficient: "All four sections are clear, in 3 to 5 pages, and each claim points to a figure, table or number."
    - weight: 5
      description: "Submitted on time"
      preemerging: "Not submitted before it closes, 10 days after the due date."
      beginning: "Submitted two or more days late, before it closes. The 10% per day late penalty also applies."
      progressing: "Submitted up to one day late. The 10% late penalty also applies."
      proficient: "Submitted on or before the due date and time."
    - weight: 3
      description: "Submission logistics"
      preemerging: "Wrong place or format, or split across several submissions."
      beginning: "Right place, but a wrong file type, several submissions, or links that do not open."
      progressing: "One submission with the right file types, with one broken link."
      proficient: "One submission on Canvas, right file types, every link opens, with the code, report and slides together."
    - weight: 4
      description: "Documented"
      preemerging: "Almost no comments or notes."
      beginning: "Some comments, but a reader cannot tell how to run it."
      progressing: "The README gives setup steps (environment, data location, how to run each step) and the code is commented, with one gap."
      proficient: "The README gives setup steps (environment, data location, how to run each step), the code is commented, and a reader can reproduce your results from the instructions alone."
    - weight: 3
      description: "All required files included"
      preemerging: "More than half of the items are missing."
      beginning: "One or two items are missing, empty, or will not open."
      progressing: "Every item is present, but one is incomplete."
      proficient: "Every item in What to Turn In is present, opens, and is complete: the project code with README, the 3 to 5 page report, the 10 minute presentation, and the supporting figures and tables."
    - weight: 3
      description: "Nothing extraneous"
      preemerging: "Build output, a virtual environment, large data files, a secret, or several old copies."
      beginning: "Several stray items (.DS_Store, __pycache__, .ipynb_checkpoints, old versions)."
      progressing: "One or two stray files that do not affect the work."
      proficient: "Only the required items, with no checkpoints, caches, environments, data dumps, old copies or secrets."
    - weight: 3
      description: "Well organized"
      preemerging: "Code, data, report and slides are mixed in one folder, or the project cannot be told apart from scratch work."
      beginning: "Some structure, but the order is hard to follow or the layout changes from section to section."
      progressing: "A clear structure with one inconsistency."
      proficient: "A clear layout (code, data or data instructions, figures, report, slides), a README at the top, and a report that follows the stages in order."
    - weight: 3
      description: "Properly named"
      preemerging: "Default or unclear names (Untitled.ipynb, final2.py, x1), and the specified names are not used."
      beginning: "Some names are clear, but others are generic or the style changes from file to file."
      progressing: "Files say whose work they are and which assignment, in the same convention as your other course files, and names in code are clear and consistent. One exception."
      proficient: "Files say whose work they are and which assignment, in the same convention as your other course files, and names in code are clear and consistent."
    - weight: 8
      description: "Use of first-draft feedback"
      preemerging: "No sign the feedback was read."
      beginning: "The feedback is mentioned, but little changes."
      progressing: "The revision changes things in response to the feedback, and a short note says what changed and why."
      proficient: "The revision responds to the feedback throughout, and a short reflection says what changed, what did not, and why."
tags:
  - machine-learning
  - explainable-ai
  - final-project
---

## What to Do

You choose a dataset and a problem, build a model, justify each choice, and explain the result to a non-expert. Work in four steps. Each step builds on the last, so keep notes as you go: they become your report.

1. **Propose (one page, submitted early).** Give:
   1. Your dataset and its source, including ethical or bias concerns.
   2. The problem and why it matters.
   3. A first idea for the model and features.
   4. How you will evaluate and interpret the results.
2. **Build and justify the model.** Develop it step by step, and motivate each decision with data or an experiment:
   1. Explore the data and justify your preprocessing.
   2. Normalize or standardize as needed, and explain why it matters for your algorithm.
   3. Choose a model form (linear, tree-based, neural network or other) and justify it.
   4. Describe your hyperparameters and how you guard against overfitting.
   5. Validate with a held-out split or cross-validation.
3. **Explain the model.** Apply at least one explainability method: feature importance (tree-based models), partial dependence, SHAP or LIME, or PCA for the structure of the data. Then explain your model's predictions in plain words for an informed non-expert, such as a policymaker, an educator, or a user. Say how explainability supports trust and responsible deployment.
4. **Evaluate and reflect.** Pick metrics that fit the task (for example accuracy, F1, RMSE, or AUC). Compare at least two models or configurations on the same split. Reflect on the trade-offs between accuracy, interpretability, and ethics.
5. **Share your work.** Write a 3 to 5 page report with four sections: data, modeling choices, evaluation, and explainability. Prepare a 10-minute presentation for a mixed technical and non-technical audience. Submit a first draft by its due date and use its feedback in your final version.

**Workload:** about 15 to 25 hours over the term (estimate; this is the final project, not a single-week assignment).

**You should see:** a reproducible repository, a report that cites its own figures, and a presentation a non-technical listener can follow. Worked Shapley values and a fairness calculation are in [the explainable AI tutorial](https://www.billmongan.com/Ursinus-CS477/Tutorials/ExplainableFairness).

## What to Turn In

Submit one ZIP on Canvas, or a link to your Git repository there if the project is a repository. It holds:

1. Your code and a `README.md` with setup steps that reproduce your results.
2. Your report as a PDF (3 to 5 pages).
3. Your presentation slides as a PDF or PPTX. Bring them to the presentation.
4. Your figures and tables, in a `figures/` folder or in the report.

The proposal is an earlier, separate submission and is not repeated in the ZIP. Name files so they say whose work they are and which assignment, in the same convention as your other course files. In a group, one member submits and every member's name appears in the README and the report.

Leave out large datasets (give a download script or link in the README), virtual environments, `__pycache__`, `.ipynb_checkpoints`, and OS and IDE files (`.DS_Store`, `.idea`, `.vscode`). In a Git repository, add a `.gitignore` for them.

## How It Is Graded

The rubric below has one row for each part of the work, then rows for timing, files, and use of the first-draft feedback.

## Self-Check

- [ ] Every modeling choice has a reason from your data or your results.
- [ ] You applied at least one explainability method, and a non-expert could follow your plain-language explanation.
- [ ] You compared at least two models or configurations on the same split.
- [ ] Your README reproduces your results, and the ZIP holds only the required items.
