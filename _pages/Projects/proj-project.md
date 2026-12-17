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
  purpose: "This capstone project allows you to integrate technical skills in machine learning and responsible AI design with communication skills that ensure explainability, reproducibility, and ethical reasoning."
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
    - weight: 3
      description: "Proposal: dataset, its source and ethical or bias considerations"
      preemerging: "Your submission gives your proposal's dataset section only in part, and it is missing the source and the ethical or bias considerations."
      beginning: "Your submission gives your proposal's dataset section, but it is unclear or incorrect on the source and the ethical or bias considerations."
      progressing: "Your submission gives your proposal's dataset section with the source and the ethical or bias considerations, with one small gap."
      proficient: "Your submission gives your proposal's dataset section with the source and the ethical or bias considerations, and you say why you chose it."
    - weight: 3
      description: "Proposal: problem, why it matters, preliminary model and features, and evaluation plan"
      preemerging: "Your submission gives your one-page proposal's problem and plan only in part, and it is missing why the problem matters, a preliminary model and features, and how you will evaluate and interpret the results."
      beginning: "Your submission gives your one-page proposal's problem and plan, but it is unclear or incorrect on why the problem matters, a preliminary model and features, and how you will evaluate and interpret the results."
      progressing: "Your submission gives your one-page proposal's problem and plan with why the problem matters, a preliminary model and features, and how you will evaluate and interpret the results, with one small gap."
      proficient: "Your submission gives your one-page proposal's problem and plan with why the problem matters, a preliminary model and features, and how you will evaluate and interpret the results, and you say why you chose it."
    - weight: 5
      description: "Exploratory data analysis and justified preprocessing"
      preemerging: "Your discussion of your discussion of the exploratory analysis and preprocessing choices is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the exploratory analysis and preprocessing choices describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the exploratory analysis and preprocessing choices cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the exploratory analysis and preprocessing choices cites specific results, explains the cause, and says what you would change or test next."
    - weight: 3
      description: "Normalization or standardization chosen and explained for your algorithm"
      preemerging: "Your normalization or standardization choice: no answer, or an answer that does not address the question."
      beginning: "Your normalization or standardization choice: an answer in a sentence with no reason."
      progressing: "Your normalization or standardization choice: a correct answer with a reason from the course material or your results."
      proficient: "Your normalization or standardization choice: a correct answer with a reason and an example or number from your own work."
    - weight: 6
      description: "Model selection and justification of the model form"
      preemerging: "Your discussion of your discussion of the justification of your model family (linear, tree-based, neural network or other) is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the justification of your model family (linear, tree-based, neural network or other) describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the justification of your model family (linear, tree-based, neural network or other) cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the justification of your model family (linear, tree-based, neural network or other) cites specific results, explains the cause, and says what you would change or test next."
    - weight: 5
      description: "Hyperparameters and regularization to prevent overfitting"
      preemerging: "Your discussion of your discussion of the hyperparameter and regularization choices is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the hyperparameter and regularization choices describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the hyperparameter and regularization choices cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the hyperparameter and regularization choices cites specific results, explains the cause, and says what you would change or test next."
    - weight: 4
      description: "Validation splits or cross-validation"
      preemerging: "Your code for the validation split or cross-validation is incomplete or does not run."
      beginning: "Your code for the validation split or cross-validation runs but gives wrong results when checked against evidence that no test data leaked into training, or you hardcoded the answer."
      progressing: "Your code for the validation split or cross-validation runs and gives correct results when checked against evidence that no test data leaked into training, with one small defect or missing check."
      proficient: "Your code for the validation split or cross-validation runs and gives correct results when checked against evidence that no test data leaked into training, and your submission shows how you verified it."
    - weight: 7
      description: "Explainability method applied (feature importance, partial dependence, SHAP, LIME or PCA)"
      preemerging: "Your figure for the explainability figures is missing, or has no axis labels or legend."
      beginning: "Your figure for the explainability figures is labeled but does not show which features drive predictions, with at least one technique applied correctly."
      progressing: "Your figure for the explainability figures is labeled and shows which features drive predictions, with at least one technique applied correctly, with one unclear part."
      proficient: "Your figure for the explainability figures is labeled, shows which features drive predictions, with at least one technique applied correctly, and your written discussion refers to it."
    - weight: 5
      description: "Plain-language explanation of the model's predictions for a lay audience"
      preemerging: "Your non-technical explanation of how and why the model behaves as it does: no answer, or an answer that does not address the question."
      beginning: "Your non-technical explanation of how and why the model behaves as it does: an answer in a sentence with no reason."
      progressing: "Your non-technical explanation of how and why the model behaves as it does: a correct answer with a reason from the course material or your results."
      proficient: "Your non-technical explanation of how and why the model behaves as it does: a correct answer with a reason and an example or number from your own work."
    - weight: 3
      description: "Trust and responsible deployment"
      preemerging: "Your discussion of your discussion of the discussion of how explainability supports trust and responsible deployment is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the discussion of how explainability supports trust and responsible deployment describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the discussion of how explainability supports trust and responsible deployment cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the discussion of how explainability supports trust and responsible deployment cites specific results, explains the cause, and says what you would change or test next."
    - weight: 4
      description: "Evaluation metrics appropriate to the task"
      preemerging: "Your code for the metrics (accuracy, F1, RMSE, AUC or others) is incomplete or does not run."
      beginning: "Your code for the metrics (accuracy, F1, RMSE, AUC or others) runs but gives wrong results when checked against a baseline and the appropriate metric for your problem, or you hardcoded the answer."
      progressing: "Your code for the metrics (accuracy, F1, RMSE, AUC or others) runs and gives correct results when checked against a baseline and the appropriate metric for your problem, with one small defect or missing check."
      proficient: "Your code for the metrics (accuracy, F1, RMSE, AUC or others) runs and gives correct results when checked against a baseline and the appropriate metric for your problem, and your submission shows how you verified it."
    - weight: 4
      description: "Comparison of multiple models or configurations"
      preemerging: "Your figure for the model comparison table or plot is missing, or has no axis labels or legend."
      beginning: "Your figure for the model comparison table or plot is labeled but does not show at least two models or configurations on the same split."
      progressing: "Your figure for the model comparison table or plot is labeled and shows at least two models or configurations on the same split, with one unclear part."
      proficient: "Your figure for the model comparison table or plot is labeled, shows at least two models or configurations on the same split, and your written discussion refers to it."
    - weight: 4
      description: "Critical reflection on accuracy, interpretability and ethical trade-offs"
      preemerging: "Your discussion of your discussion of the reflection on trade-offs and limitations is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the reflection on trade-offs and limitations describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the reflection on trade-offs and limitations cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the reflection on trade-offs and limitations cites specific results, explains the cause, and says what you would change or test next."
    - weight: 7
      description: "10 minute presentation for a mixed technical and non-technical audience"
      preemerging: "Your discussion of your discussion of the presentation (problem, method, results and explainability, understandable to a layperson, and within 10 minutes) is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the presentation (problem, method, results and explainability, understandable to a layperson, and within 10 minutes) describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the presentation (problem, method, results and explainability, understandable to a layperson, and within 10 minutes) cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the presentation (problem, method, results and explainability, understandable to a layperson, and within 10 minutes) cites specific results, explains the cause, and says what you would change or test next."
    - weight: 5
      description: "Report covers data, modeling choices, evaluation and explainability in 3 to 5 pages"
      preemerging: "Your submission gives the report only in part, and it is missing its four sections (data, modeling choices, evaluation, explainability analysis) within 3 to 5 pages."
      beginning: "Your submission gives the report, but it is unclear or incorrect on its four sections (data, modeling choices, evaluation, explainability analysis) within 3 to 5 pages."
      progressing: "Your submission gives the report with its four sections (data, modeling choices, evaluation, explainability analysis) within 3 to 5 pages, with one small gap."
      proficient: "Your submission gives the report with its four sections (data, modeling choices, evaluation, explainability analysis) within 3 to 5 pages, and you say why you chose it."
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
      proficient: "One submission, as the assignment's stages ask, in the course submission system (Canvas) with the code, report and slides together, correct file types, and every link opens."
    - weight: 4
      description: "Documentation"
      preemerging: "Almost no comments or notes, and a reader cannot tell how to run your work."
      beginning: "Some comments or notes, but a reader cannot tell how to install, run or reproduce the results."
      progressing: "The README gives reproducible setup instructions (environment, data location, how to run each step), and the code is commented, with one gap."
      proficient: "The README gives reproducible setup instructions (environment, data location, how to run each step), and the code is commented, and a reader can run it from the instructions alone."
    - weight: 3
      description: "All required files included"
      preemerging: "More than half of the items in What to Turn In are missing."
      beginning: "One or two required items are missing, empty, or will not open."
      progressing: "Every required item is present and opens, but one is incomplete."
      proficient: "Every item in What to Turn In is present, opens, and is complete: the full project code with README, the 3 to 5 page report, the 10 minute presentation, and the supporting figures and tables."
    - weight: 3
      description: "Nothing extraneous"
      preemerging: "The submission includes build output, a virtual environment, large data files, a secret, or several old copies."
      beginning: "The submission includes several stray items (.DS_Store, __pycache__, .ipynb_checkpoints, duplicate or old versions)."
      progressing: "One or two stray files that do not affect the work."
      proficient: "Only the required items: no checkpoints, caches, virtual environments, data dumps, old copies or secrets."
    - weight: 3
      description: "Organization"
      preemerging: "Code, data, report and slides are mixed in one folder, or the project cannot be told apart from scratch work."
      beginning: "Some structure, but the order is hard to follow or the layout changes from section to section."
      progressing: "A clear structure with one inconsistency."
      proficient: "A clear layout (code, data or data instructions, figures, report, slides), a README at the top, and a report that follows the stages in order."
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
  - machine-learning
  - explainable-ai
  - final-project
---

# Overview

The final project synthesizes all concepts explored throughout the term in **machine learning**, **model design**, and **AI explainability**. You will select a dataset and problem domain, construct a suitable model, and justify every methodological choice you make. You will then assess both **quantitative performance** and **qualitative interpretability** of your model.

---

## Stage 1 — Project Proposal

Submit a one-page proposal describing:
- The dataset and its source (including ethical or bias considerations).
- The problem to be solved and why it matters.
- Preliminary thoughts on the model, algorithm, and features you might use.
- How you intend to evaluate and interpret model results.

---

## Stage 2 — Model Development and Justification

Develop your model in an iterative, documented manner. Each major design decision should be motivated by data analysis or experimental reasoning.

**Checklist:**
- Perform exploratory data analysis and justify preprocessing decisions.
- Normalize or standardize features as appropriate, explaining why your choice matters for your algorithm.
- Select your model and justify its form (linear, tree-based, neural network, etc.).
- Describe hyperparameters and regularization strategies to prevent overfitting.
- Evaluate the model using validation splits or cross-validation.

---

## Stage 3 — Explainability and Usability

Demonstrate interpretability and usability by applying **explainable AI** methods. Your audience should understand *how* and *why* your model behaves as it does.

Possible techniques include:
- **Feature Importance Analysis** (tree-based models)
- **Partial Dependence Plots**
- **SHAP or LIME** visualizations for feature contributions
- **Principal Component Analysis (PCA)** for understanding data or latent structure

You must also explain your model’s predictions in **non-technical terms** suitable for an informed layperson, such as policymakers, educators, or end users. Discuss how explainability contributes to *trust* and *responsible deployment*.

---

## Stage 4 — Evaluation and Reflection

You will assess the effectiveness of your approach using appropriate metrics (e.g., accuracy, F1, RMSE, AUC). Your report should compare multiple models or configurations and include a critical reflection on trade-offs between accuracy, interpretability, and ethical implications.

---

## Stage 5 — Submission and Presentation

**Deliverables:**
1. Full project code and README with reproducible setup instructions.
2. A 3–5 page report covering data, modeling choices, evaluation, and explainability analysis.
3. A 10-minute presentation summarizing your project for a mixed technical/non-technical audience.
4. Supporting figures, tables, and visuals that clarify your results and reasoning.

---

## What to Turn In

1. Submit one ZIP file on the course Learning Management System (Canvas), or a link to your Git repository there if the project is a repository. Include the items below inside it.
2. Code and a `README.md` with reproducible setup instructions.
3. Your report as a PDF (3 to 5 pages).
4. Your 10-minute presentation slides as a PDF or PPTX. Submit them with the ZIP and bring them to the presentation.
5. Your figures and tables, in a `figures/` folder or embedded in the report.
6. The Stage 1 proposal is an earlier, separate submission and is not repeated in the final ZIP.
7. Do not include large datasets (give a download script or link in the README), virtual environments, `__pycache__`, `.ipynb_checkpoints`, or OS and IDE files (`.DS_Store`, `.idea`, `.vscode`). If you submit a Git repository, add a `.gitignore` for them.
8. Name files clearly and use the same naming convention throughout. This page requires no particular names.
9. If you work in a group, one member submits and every member's name appears in the README and the report.

---

### Submission Rubric

See the **rubric** section in this assignment for the detailed evaluation breakdown. Each stage contributes proportionally to your final project score.
