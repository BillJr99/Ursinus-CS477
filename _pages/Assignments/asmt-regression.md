---
layout: assignment
permalink: Assignments/Regression
title: "Programming Assignment: Regression Models"

info:
  points: 100
  purpose: "To build linear and logistic regression models yourself and with scikit-learn, and to explain what your results say about generalization."
  tilt:
    task: "Pick two datasets, fit linear and logistic regression from scratch and with scikit-learn, study regularization, and write up what the plots tell you."
    criteria: "I look for correct fits that match the library, honest train and test numbers, plots you refer to in words, and a report that ties the results to the theory."
  goals:
    - "Demonstrate the ability to select, justify, and clearly describe datasets appropriate for linear and logistic regression analyses."
    - "Implement linear regression and logistic regression from scratch (NumPy only) and validate correctness against closed-form or reference solutions."
    - "Apply scikit-learn implementations for both models, selecting appropriate preprocessing and hyperparameters."
    - "Evaluate model generalization using principled train/test protocols and appropriate metrics (RMSE, <span>\\(R^2\\)</span>, Accuracy, Precision, Recall, F1, ROC AUC)."
    - "Analyze the effects of L2 (Ridge) and L1 (Lasso) regularization, with attention to the bias-variance trade-off and coefficient behavior."
    - "Interpret residuals, ROC curves, and hyperparameter sweep plots to diagnose underfitting and overfitting and inform model improvement."
    - "Articulate theoretically grounded reflections connecting optimization dynamics, regularization, and generalization performance."
    - "Produce a reproducible workflow with clear documentation, fixed random seeds, and environment/version disclosure."
  concepts:
    - "Supervised learning: regression vs classification, the design matrix with an intercept column."
    - "Optimization: normal equations, gradient descent, learning rate and convergence."
    - "Logistic regression: sigmoid, cross-entropy loss, decision boundaries."
    - "Regularization: Ridge (L2) and Lasso (L1), shrinkage, sparsity, the bias-variance trade-off."
    - "Evaluation: train/test splits, RMSE and <span>\\(R^2\\)</span> vs Accuracy, Precision, Recall, F1, ROC AUC."
    - "Diagnostics: residual plots, ROC curves, decision regions."
    - "Tuning: grids over lambda (or C), learning rates, iteration limits."
    - "Preprocessing: scaling and standardization."
    - "Reproducibility: fixed seeds, versions, documented code."
  first_draft:
    description: "A short first draft, scored 1 to 3 in each category. Submit it by its due date and use the feedback in your final draft."
    rubric:
      - description: "Datasets chosen and described"
        one: "No dataset chosen, or one that was a class case study."
        two: "One dataset is chosen and described, or both are chosen but the features and target are not described."
        three: "Both datasets are chosen, sourced and described, with X and y built and split."
      - description: "Linear regression working"
        one: "No regression code runs yet."
        two: "The closed-form fit runs, but there are no train and test metrics or loss curve."
        three: "The from-scratch fit runs with train and test RMSE and a gradient descent loss curve."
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
        three: "The names the assignment specifies are followed (for example X, y, theta, alpha and lambda), and any other names are clear and use one convention throughout."
  rubric:
    - weight: 8
      description: "Dataset selection and description (one regression and one classification dataset, each at least 100 samples and 2 features, not a class case study)"
      preemerging: "One or both datasets are only partly described: the source, the meaning of each feature, or the target is missing."
      beginning: "Both datasets are given, but the source, the meaning of each feature, or the target is unclear or wrong."
      progressing: "Both datasets come with source, feature meanings, and target, with one small gap."
      proficient: "Both datasets come with source, feature meanings, and target, and you say why you chose each one."
    - weight: 4
      description: "Design matrix X, target y and a distinct train/test split"
      preemerging: "X, y or the split is incomplete or does not run."
      beginning: "They run, but a check that no test rows are used in training fails, or the answer is hardcoded."
      progressing: "They run and the no-leak check passes, with one small defect or missing check."
      proficient: "They run, the no-leak check passes, and your submission shows how you verified it."
    - weight: 8
      description: "Part 1: linear regression from scratch (closed-form or lstsq, QR or SVD, with a column of ones; no polynomial or scaled features)"
      preemerging: "Incomplete or does not run."
      beginning: "Runs, but the coefficients do not match the library's, or the answer is hardcoded."
      progressing: "Runs and matches the library's coefficients, with one small defect or missing check."
      proficient: "Runs, matches the library's coefficients, and your submission shows how you verified it."
    - weight: 7
      description: "Part 1: gradient descent loss curve and best learning rate"
      preemerging: "The MSE versus iteration curve is missing, or has no axis labels or legend."
      beginning: "Labeled, but it does not show convergence with the iteration count and the learning rate that gave the best curve."
      progressing: "Labeled and shows convergence with iteration count and best learning rate, with one unclear part."
      proficient: "Labeled, shows convergence with iteration count and best learning rate, and your discussion refers to it."
    - weight: 5
      description: "Part 1: library linear regression with Ridge and Lasso (and polynomial terms if the data is nonlinear)"
      preemerging: "LinearRegression, Ridge and Lasso fits with parameters and predictions are incomplete or do not run."
      beginning: "They run, but disagree with the library output, or a stated reason for any polynomial terms is missing, or the answer is hardcoded."
      progressing: "They run and agree with the library output with a stated reason for any polynomial terms, with one small defect."
      proficient: "They run, agree with the library output with a stated reason for any polynomial terms, and your submission shows how you verified it."
    - weight: 6
      description: "Part 1: train and test RMSE and R-squared, and the residual plot"
      preemerging: "The residuals versus fitted plot is missing, or has no axis labels or legend, or train and test RMSE and R-squared are missing."
      beginning: "Labeled with numbers reported, but it shows no residual structure that you comment on."
      progressing: "Labeled, shows residual structure that you comment on, with one unclear part."
      proficient: "Labeled, shows residual structure that you comment on, and your discussion refers to it."
    - weight: 8
      description: "Part 2: logistic regression from scratch (sigmoid, binary cross-entropy, gradient descent, loss tracked each iteration)"
      preemerging: "Incomplete or does not run."
      beginning: "Runs, but the loss curve does not fall, or the answer is hardcoded."
      progressing: "Runs with a falling loss curve, with one small defect or missing check."
      proficient: "Runs with a falling loss curve, and your submission shows how you verified it."
    - weight: 6
      description: "Part 2: library logistic regression with a Pipeline (scaling and optional polynomial features with switches, L1 and L2 options)"
      preemerging: "Incomplete or does not run."
      beginning: "Runs, but the configurations disagree with the results you report for each, or the answer is hardcoded."
      progressing: "Runs and matches the reported results for each configuration, with one small defect."
      proficient: "Runs, matches the reported results for each configuration, and your submission shows how you verified it."
    - weight: 7
      description: "Part 2: classification metrics, confusion matrix, ROC curve and the effect of scaling"
      preemerging: "The confusion matrix and ROC curve (plus decision regions for two features) are missing, or have no axis labels or legend."
      beginning: "Labeled, but train and test F1 and ROC AUC with and without scaling are missing."
      progressing: "Labeled with F1 and ROC AUC with and without scaling, with one unclear part."
      proficient: "Labeled with F1 and ROC AUC with and without scaling, and your discussion refers to them."
    - weight: 9
      description: "Regularization analysis (Ridge and Lasso: train and test RMSE versus lambda, and coefficient changes)"
      preemerging: "A sentence or two with no evidence from your own results."
      beginning: "Describes the analysis but ties it to no plot, table or number from your run."
      progressing: "Cites specific numbers or plots from your run and explains the cause."
      proficient: "Cites specific results, explains the cause, and says what you would change or test next."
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
      proficient: "One submission, in the course submission system (Canvas) as the page lists, correct file types, and every link opens."
    - weight: 4
      description: "Documented"
      preemerging: "Almost no comments or notes, and a reader cannot tell how to run your work."
      beginning: "Some comments or notes, but a reader cannot tell what each stage does or how to run it."
      progressing: "Code has docstrings or comments on each function, markdown notes explain each stage, and seeds, hyperparameters and library versions are listed, with one gap."
      proficient: "Code has docstrings or comments on each function, markdown notes explain each stage, and seeds, hyperparameters and library versions are listed, and a reader can run it from the instructions alone."
    - weight: 3
      description: "All required files included"
      preemerging: "More than half of the items in What to Turn In are missing."
      beginning: "One or two required items are missing, empty, or will not open."
      progressing: "Every required item is present and opens, but one is incomplete."
      proficient: "Every item in What to Turn In is present, opens, and is complete: one or two notebooks (regression and classification), the plots, the roughly two page report, and the software versions list."
    - weight: 3
      description: "Nothing extraneous"
      preemerging: "The submission includes build output, a virtual environment, large data files, a secret, or several old copies."
      beginning: "The submission includes several stray items (.DS_Store, __pycache__, .ipynb_checkpoints, duplicate or old versions)."
      progressing: "One or two stray files that do not affect the work."
      proficient: "Only the required items: no checkpoints, caches, virtual environments, data dumps, old copies or secrets."
    - weight: 3
      description: "Well organized"
      preemerging: "The notebook or files are in no clear order, or cells fail when run top to bottom."
      beginning: "Some structure, but the order is hard to follow or the layout changes from section to section."
      progressing: "A clear structure with one inconsistency."
      proficient: "The notebook follows the stage order with a heading per stage, runs top to bottom without edits, and formatting is consistent."
    - weight: 3
      description: "Properly named"
      preemerging: "Files and code have default or unclear names (Untitled.ipynb, final2.py, x1), and the names the assignment specifies are not used."
      beginning: "Some names are clear or follow the assignment, but others are generic, or the naming style is inconsistent."
      progressing: "The names the assignment specifies are followed (for example X, y, theta, alpha and lambda), and any other names are clear and use one convention throughout, with one exception."
      proficient: "The names the assignment specifies are followed (for example X, y, theta, alpha and lambda), and any other names are clear and use one convention throughout. No particular convention is required."
    - weight: 8
      description: "Use of first draft feedback"
      preemerging: "No sign that the first-draft feedback was read, and the revision does not mention it."
      beginning: "The feedback is mentioned, but the revision changes little."
      progressing: "The revision changes things in response to the feedback, and a short note says what changed and why."
      proficient: "The revision responds to the feedback throughout, and a short reflection says what changed, what did not, and why."
tags:
  - regression
---

> **Workload:** about 9 hours. The two from-scratch fits and the regularization grid take the longest.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/Regression_From_Scratch_and_Sklearn.ipynb)

Start from the [starter notebook](https://colab.research.google.com/github/BillJr99/Ursinus-CS477/blob/gh-pages/files/notebooks/Regression_From_Scratch_and_Sklearn.ipynb): every provided block runs, and each graded step is a TODO cell.

## What to Do

Work in one or two Jupyter notebooks (one for regression, one for classification, or both in one). Fix every random seed and write down your library versions as you go, so a reader can rerun everything.

1. Pick two datasets: one regression (a continuous target) and one classification (binary preferred, multiclass allowed). Each needs at least 100 samples and at least 2 features, and neither may be a class case study. Good sources: the [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/index.php), [OpenML](https://www.openml.org/), [Kaggle Datasets](https://www.kaggle.com/datasets), or [`sklearn.datasets`](https://scikit-learn.org/stable/datasets/toy_dataset.html). Try [California Housing](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html), [Auto MPG](https://archive.ics.uci.edu/ml/datasets/auto+mpg), or [Wine Quality](https://archive.ics.uci.edu/ml/datasets/wine+quality) for regression, and [Breast Cancer Wisconsin](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html), [Pima Indians Diabetes](https://archive.ics.uci.edu/dataset/53/pima+indians+diabetes+database), [Titanic Survival](https://www.kaggle.com/c/titanic/data), or [Iris](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html) (two classes only) for classification. A small synthetic set you make yourself works too. Both a synthetic default and your own dataset are allowed. The published check numbers below hold only for the starter defaults; with your own data, report your own numbers instead of matching them. With the synthetic defaults, write that each feature is a generated numeric column (`x1` to `x4`) with no meaning beyond its name, and describe the target the way the loader defines it.
   *You should see:* two datasets with at least 100 rows each, and a one-line reason each one fits its task.
2. Describe each dataset: its source, what each feature means, and what the target is. Then build the design matrix `X` and the target vector `y` as clean NumPy arrays, and split them into distinct train and test sets (for example `train_test_split(X, y, test_size=0.2, random_state=7)`). Check that no test row is used in training, and say how you verified it. Do not train on the testing set.
   *You should see:* `X` and `y` with matching row counts, and a check that no test row appears in the training split. With the starter defaults: 240 train rows, 60 test rows, 0 overlap.
3. Fit linear regression from scratch. Use the closed form with a column of ones, with no polynomial or scaled features:

   $$
   \boldsymbol{\theta}^* = (\tilde{X}^\top \tilde{X})^{-1}\tilde{X}^\top \mathbf{y},
   $$

   where $$\tilde{X} = [\mathbf{1}\;X]$$. Check your coefficients against the library's. Then fit the same model by gradient descent, plot the MSE versus iteration loss curve, and report which learning rate gave the best curve. Try several. Choose the rate with the lowest final loss; when two rates end about equal, keep the one that reached that loss first.
   *You should see:* your closed-form coefficients within a small tolerance of `LinearRegression`, and a loss curve that falls and then levels off. With the starter defaults the coefficients match to about 1e-13 or smaller.
4. Fit the library version (`LinearRegression`), adding scaled polynomial terms only if your data is nonlinear, with a switch to turn scaling on or off and a degree switch for the polynomial terms (a degree of 1 means no polynomial terms). Then fit Ridge and Lasso over $$\lambda \in \{10^{-3}, 10^{-2}, 10^{-1}, 1, 10\}$$. Compare coefficients, predictions, and train and test RMSE for every configuration, and say why you used polynomial terms or why you did not.
   *You should see:* a table of train and test RMSE for each lambda, with the coefficients printed beside it.
5. Report train and test RMSE and R-squared, and plot residuals versus fitted values. Comment on any structure you see: a pattern in the residuals tells you what the model is missing.
   *You should see:* two RMSE numbers and an R-squared for train and test, and a residual plot with the points scattered around zero. With the starter defaults: train RMSE 20.20, test RMSE 19.56, train R-squared 0.920, test R-squared 0.928.
6. Fit logistic regression from scratch with the sigmoid and binary cross-entropy loss:

   $$
   \sigma(z) = 1 / (1 + e^{-z})
   $$

   $$
   J(\boldsymbol{\theta}) = -\frac{1}{n}\sum_i \left[y_i \log \hat{p}_i + (1 - y_i) \log (1 - \hat{p}_i)\right],
   \quad
   \nabla J = \frac{1}{n}X^\top(\hat{\mathbf{p}} - \mathbf{y}),
   $$

   Optimize by gradient descent and check your gradient numerically. Run it on the unscaled features with a small learning rate and on standardized features with a larger one.
   *You should see:* both loss curves fall every iteration, and the standardized run gets low in far fewer iterations (about 70 to reach 0.1; the unscaled run at lr=1e-3 is still about 0.17 after 5000). The numerical gradient check agrees with the analytic gradient to about 1e-9 or smaller. Explain why the feature scales change the rate you can use.
7. Fit the library version (`LogisticRegression` in a `Pipeline` with scaling and optional polynomial features, each with a switch). Build the classifier with the provided `make_logistic(C=..., penalty=...)` helper: scikit-learn 1.10 replaced `penalty` and `C` with `alpha` and `l1_ratio`, and the helper takes `penalty` and `C` on every version. Pass a high enough `max_iter` (for example 5000) so the saga solver used for elastic net converges; at the default 100 it prints a `ConvergenceWarning` and stops early. Tune the inverse regularization strength `C` over a logarithmic grid, trying L1 and L2 separately and together. Standardize your features first: scaling keeps the optimization stable and the coefficients comparable.
   *You should see:* AUC and F1 for each C, and a coefficient vector whose L1 fit has some exact zeros when you ask for them.
8. Report Accuracy, Precision, Recall, F1, and ROC AUC on train and test, with and without scaling. Plot the confusion matrix and the ROC curve, and call the provided `plot_decision_regions` on two features with a model fitted on those two features for that plot. Scaling changes how fast the solver converges; your numbers should show it.
   *You should see:* four metrics for train and test with and without scaling, a confusion matrix, an ROC curve and, for two features, shaded decision regions. With the starter defaults: unscaled test accuracy 0.967 and F1 0.967 in 44 iterations; scaled test accuracy 0.950 and F1 0.951 in 8 iterations; ROC AUC 0.942 both ways.
9. Write the analysis the regularization rubric row asks for. For Ridge and Lasso, plot train and test RMSE versus lambda and track what happens to the coefficients: which ones shrink, which ones go to zero, and what the train and test gap says about bias and variance. Tie every claim to a plot, table, or number from your run.
   *You should see:* a lambda-versus-RMSE plot, and a sentence naming where the test error turns.
10. Submit a first draft by its due date, use the feedback in the final draft (the rubric's last row scores this), and turn in the report below. A roughly two page report holds the dataset rationale, the modeling choices, the evaluation results, and the key insights.
   *You should see:* a first draft with the two datasets, the two from-scratch fits and a question, and a report whose every claim points at a plot or number.

## What to Turn In

Submit one ZIP file on Canvas. It holds your one or two notebooks (clearly labeled for the regression and the classification task) and your report as a PDF. Name files clearly and use the same naming convention throughout; this page requires no particular names.

1. One or two Jupyter notebooks (`.ipynb`) with clean, commented code, markdown explanations, and plots of metrics versus hyperparameters ($$\lambda$$, $$\alpha$$), loss curves, ROC curves, and residual plots.
2. A roughly two page report (PDF) with the dataset rationale, modeling choices, evaluation results, and key insights.
3. A short list of your software versions (run `pip freeze` on what you used, or copy the versions from your notebook's first cell).
4. A small data file only if the notebook cannot download your dataset. Do not include large datasets, virtual environments, `__pycache__`, `.ipynb_checkpoints`, or OS and IDE files (`.DS_Store`, `.idea`, `.vscode`).

## How It Is Graded

The rubric below lists every item. The content rows score the fits, the plots, and the write-up; the last rows score the on-time submission, the shape of your files, and how you used the first-draft feedback.

## Self-Check

- [ ] Both datasets meet the size rule, neither is a class case study, and the split keeps test rows out of training.
- [ ] Every fit has a from-scratch version checked against the library.
- [ ] Every plot is labeled, and the write-up refers to it.
- [ ] The notebook runs top to bottom, and the ZIP holds only the required items.

## Reflection (optional practice)

Reflect on your whole run in [the optional reflection practice](https://www.billmongan.com/Ursinus-CS477/Assignments/RegressionReflection): where did your models overfit or underfit, what did regularization and normalization change, and what would you try next? Point at your own plots and numbers.
