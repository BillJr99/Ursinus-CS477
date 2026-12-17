---
layout: assignment
permalink: Assignments/Regression
title: "Programming Assignment: Regression Models"

info:
  points: 100
  goals:
    - "Demonstrate the ability to select, justify, and clearly describe datasets appropriate for linear and logistic regression analyses."
    - "Implement linear regression and logistic regression from scratch (NumPy only) and validate correctness against closed-form or reference solutions."
    - "Apply scikit-learn implementations for both models, selecting appropriate preprocessing and hyperparameters."
    - "Evaluate model generalization using principled train/test protocols and appropriate metrics (RMSE, <span>\\(R^2\\)</span>, Accuracy, Precision, Recall, F1, ROC AUC)."
    - "Analyze the effects of L2 (Ridge) and L1 (Lasso) regularization, with attention to the bias–variance trade-off and coefficient behavior."
    - "Interpret residuals, ROC curves, and hyperparameter sweep plots to diagnose underfitting and overfitting and inform model improvement."
    - "Articulate theoretically grounded reflections connecting optimization dynamics, regularization, and generalization performance."
    - "Produce a reproducible workflow with clear documentation, fixed random seeds, and environment/version disclosure."
  concepts:
    - "Problem formulation: supervised learning, regression vs classification, and the design matrix with intercept augmentation."
    - "Optimization: normal equations, least squares, gradient descent (learning rate, convergence criteria), and convexity."
    - "Logistic regression: sigmoid function, cross-entropy loss, decision boundaries, and probabilistic interpretation of outputs."
    - "Regularization: Ridge (L2) and Lasso (L1), geometric intuition, coefficient shrinkage and sparsity, and the bias–variance trade-off."
    - "Model evaluation: train/test splits, stratified sampling, and regression metrics (RMSE, <span>\\(R^2\\)</span>) vs classification metrics (Accuracy, Precision, Recall, F1, ROC AUC)."
    - "Diagnostics and visualization: residual plots, ROC curves, calibration analysis, and decision region visualization."
    - "Hyperparameter tuning: systematic grids over λ (or C), learning rate schedules, iteration limits, and early-stopping heuristics."
    - "Data preprocessing: feature scaling and standardization, intercept handling, and basic feature engineering considerations."
    - "Reproducibility and software engineering practices: fixed random seeds, configuration capture, versioning, and structured, documented code."
  tasks:
    - "Select two datasets: one for regression (continuous target, ≥100 samples, ≥2 features) and one for classification (binary or multiclass). Provide a clear description for each dataset, including its source, features, target definition, summary statistics, and preprocessing steps."
    - "Implement linear regression from scratch using NumPy, either through the normal equation with matrix decomposition or via gradient descent, and validate correctness on a simple synthetic example."
    - "Reproduce the linear regression analysis using scikit-learn’s LinearRegression API and compare model coefficients, predictions, and generalization performance to the from-scratch results."
    - "Evaluate linear regression using RMSE and <span>\\(R^2\\)</span> metrics on both training and testing sets, and visualize residuals versus fitted values to identify systematic patterns."
    - "Perform a regularization study for Ridge and Lasso regression using λ ∈ {1e-3, 1e-2, 1e-1, 1, 10}, comparing train/test RMSE and plotting performance trends to interpret bias–variance behavior."
    - "Implement logistic regression from scratch using the sigmoid activation and binary cross-entropy loss, optimizing via gradient descent and verifying gradient correctness numerically."
    - "Apply scikit-learn’s LogisticRegression with standardized features, tuning the inverse regularization parameter C across a logarithmic grid, and report Accuracy, Precision, Recall, F1, and ROC AUC metrics."
    - "Plot ROC curves for binary classification and, if applicable, visualize decision regions for 2D feature spaces to illustrate model boundaries and separability."
    - "Analyze the effect of regularization (L2 penalty) and hyperparameters (learning rate, max iterations) on convergence, training stability, and overfitting versus underfitting trends."
    - "Write a reflective summary comparing train/test outcomes, relating λ and learning rate to generalization and convergence behavior, and integrating theoretical justifications for observed phenomena."
    - "Submit a complete, reproducible notebook containing clean code, markdown explanations, and plots, along with a two-page report summarizing datasets, modeling choices, evaluation results, and key insights."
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
        three: "The names the assignment specifies are followed (for example X, y, theta, alpha and lambda), and any other names are clear and use one convention throughout."
  rubric:
    - weight: 8
      description: "Dataset selection and description"
      preemerging: "Your submission gives Each of the two datasets (one regression, one classification, each at least 100 samples and 2 features, not a class case study) only in part, and it is missing its source, the meaning of each feature, and the target."
      beginning: "Your submission gives Each of the two datasets (one regression, one classification, each at least 100 samples and 2 features, not a class case study), but it is unclear or incorrect on its source, the meaning of each feature, and the target."
      progressing: "Your submission gives Each of the two datasets (one regression, one classification, each at least 100 samples and 2 features, not a class case study) with its source, the meaning of each feature, and the target, with one small gap."
      proficient: "Your submission gives Each of the two datasets (one regression, one classification, each at least 100 samples and 2 features, not a class case study) with its source, the meaning of each feature, and the target, and you say why you chose it."
    - weight: 4
      description: "Design matrix X, target y and a distinct train/test split"
      preemerging: "Your code for Clean NumPy arrays X and y and a train/test split is incomplete or does not run."
      beginning: "Your code for Clean NumPy arrays X and y and a train/test split runs but gives wrong results when checked against a check that no test rows are used in training, or you hardcoded the answer."
      progressing: "Your code for Clean NumPy arrays X and y and a train/test split runs and gives correct results when checked against a check that no test rows are used in training, with one small defect or missing check."
      proficient: "Your code for Clean NumPy arrays X and y and a train/test split runs and gives correct results when checked against a check that no test rows are used in training, and your submission shows how you verified it."
    - weight: 7
      description: "Part 1: linear regression from scratch"
      preemerging: "Your code for the closed-form (or lstsq, QR or SVD) fit using a column of ones, with no polynomial or scaled features is incomplete or does not run."
      beginning: "Your code for the closed-form (or lstsq, QR or SVD) fit using a column of ones, with no polynomial or scaled features runs but gives wrong results when checked against the library's coefficients, or you hardcoded the answer."
      progressing: "Your code for the closed-form (or lstsq, QR or SVD) fit using a column of ones, with no polynomial or scaled features runs and gives correct results when checked against the library's coefficients, with one small defect or missing check."
      proficient: "Your code for the closed-form (or lstsq, QR or SVD) fit using a column of ones, with no polynomial or scaled features runs and gives correct results when checked against the library's coefficients, and your submission shows how you verified it."
    - weight: 6
      description: "Part 1: gradient descent loss curve and best learning rate"
      preemerging: "Your figure for the MSE versus iteration loss curve is missing, or has no axis labels or legend."
      beginning: "Your figure for the MSE versus iteration loss curve is labeled but does not show convergence, annotated with iteration count, and the learning rate that gave the best curve."
      progressing: "Your figure for the MSE versus iteration loss curve is labeled and shows convergence, annotated with iteration count, and the learning rate that gave the best curve, with one unclear part."
      proficient: "Your figure for the MSE versus iteration loss curve is labeled, shows convergence, annotated with iteration count, and the learning rate that gave the best curve, and your written discussion refers to it."
    - weight: 5
      description: "Part 1: library linear regression with Ridge and Lasso (and polynomial terms if the data is nonlinear)"
      preemerging: "Your code for LinearRegression, Ridge and Lasso fits with fitted parameters and predictions is incomplete or does not run."
      beginning: "Your code for LinearRegression, Ridge and Lasso fits with fitted parameters and predictions runs but gives wrong results when checked against the library output and a stated reason for any polynomial terms, or you hardcoded the answer."
      progressing: "Your code for LinearRegression, Ridge and Lasso fits with fitted parameters and predictions runs and gives correct results when checked against the library output and a stated reason for any polynomial terms, with one small defect or missing check."
      proficient: "Your code for LinearRegression, Ridge and Lasso fits with fitted parameters and predictions runs and gives correct results when checked against the library output and a stated reason for any polynomial terms, and your submission shows how you verified it."
    - weight: 6
      description: "Part 1: train and test RMSE and R-squared, and the residual plot"
      preemerging: "Your figure for the residuals versus fitted values plot (with train and test RMSE and R-squared reported) is missing, or has no axis labels or legend."
      beginning: "Your figure for the residuals versus fitted values plot (with train and test RMSE and R-squared reported) is labeled but does not show residual structure that you comment on."
      progressing: "Your figure for the residuals versus fitted values plot (with train and test RMSE and R-squared reported) is labeled and shows residual structure that you comment on, with one unclear part."
      proficient: "Your figure for the residuals versus fitted values plot (with train and test RMSE and R-squared reported) is labeled, shows residual structure that you comment on, and your written discussion refers to it."
    - weight: 7
      description: "Part 2: logistic regression from scratch"
      preemerging: "Your code for the sigmoid, binary cross-entropy and gradient descent updates, with the loss tracked each iteration is incomplete or does not run."
      beginning: "Your code for the sigmoid, binary cross-entropy and gradient descent updates, with the loss tracked each iteration runs but gives wrong results when checked against a falling loss curve, or you hardcoded the answer."
      progressing: "Your code for the sigmoid, binary cross-entropy and gradient descent updates, with the loss tracked each iteration runs and gives correct results when checked against a falling loss curve, with one small defect or missing check."
      proficient: "Your code for the sigmoid, binary cross-entropy and gradient descent updates, with the loss tracked each iteration runs and gives correct results when checked against a falling loss curve, and your submission shows how you verified it."
    - weight: 5
      description: "Part 2: library logistic regression with a Pipeline"
      preemerging: "Your code for LogisticRegression in a Pipeline with scaling and optional polynomial features, switches to turn them on and off, and L1 and L2 options is incomplete or does not run."
      beginning: "Your code for LogisticRegression in a Pipeline with scaling and optional polynomial features, switches to turn them on and off, and L1 and L2 options runs but gives wrong results when checked against results from each configuration, or you hardcoded the answer."
      progressing: "Your code for LogisticRegression in a Pipeline with scaling and optional polynomial features, switches to turn them on and off, and L1 and L2 options runs and gives correct results when checked against results from each configuration, with one small defect or missing check."
      proficient: "Your code for LogisticRegression in a Pipeline with scaling and optional polynomial features, switches to turn them on and off, and L1 and L2 options runs and gives correct results when checked against results from each configuration, and your submission shows how you verified it."
    - weight: 6
      description: "Part 2: classification metrics, confusion matrix, ROC curve and the effect of scaling"
      preemerging: "Your figure for the confusion matrix and ROC curve (plus decision regions when there are two features) is missing, or has no axis labels or legend."
      beginning: "Your figure for the confusion matrix and ROC curve (plus decision regions when there are two features) is labeled but does not show train and test RMSE, F1 and ROC AUC, with results with and without scaling."
      progressing: "Your figure for the confusion matrix and ROC curve (plus decision regions when there are two features) is labeled and shows train and test RMSE, F1 and ROC AUC, with results with and without scaling, with one unclear part."
      proficient: "Your figure for the confusion matrix and ROC curve (plus decision regions when there are two features) is labeled, shows train and test RMSE, F1 and ROC AUC, with results with and without scaling, and your written discussion refers to it."
    - weight: 7
      description: "Regularization analysis"
      preemerging: "Your discussion of your discussion of the Ridge and Lasso analysis (train and test RMSE versus lambda, and coefficient changes) is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the Ridge and Lasso analysis (train and test RMSE versus lambda, and coefficient changes) describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the Ridge and Lasso analysis (train and test RMSE versus lambda, and coefficient changes) cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the Ridge and Lasso analysis (train and test RMSE versus lambda, and coefficient changes) cites specific results, explains the cause, and says what you would change or test next."
    - weight: 7
      description: "Reflection on generalization"
      preemerging: "Your discussion of your discussion of the reflection on overfitting and underfitting, with the train and test gap and the effect of regularization and normalization is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the reflection on overfitting and underfitting, with the train and test gap and the effect of regularization and normalization describes it but does not tie it to a plot, table or number from your run."
      progressing: "Your discussion of your discussion of the reflection on overfitting and underfitting, with the train and test gap and the effect of regularization and normalization cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of your discussion of the reflection on overfitting and underfitting, with the train and test gap and the effect of regularization and normalization cites specific results, explains the cause, and says what you would change or test next."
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
      proficient: "One submission, in the course submission system (Canvas) as the page lists, correct file types, and every link opens."
    - weight: 4
      description: "Documentation"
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
      description: "Organization"
      preemerging: "The notebook or files are in no clear order, or cells fail when run top to bottom."
      beginning: "Some structure, but the order is hard to follow or the layout changes from section to section."
      progressing: "A clear structure with one inconsistency."
      proficient: "The notebook follows the stage order with a heading per stage, runs top to bottom without edits, and formatting is consistent."
    - weight: 3
      description: "Naming"
      preemerging: "Files and code have default or unclear names (Untitled.ipynb, final2.py, x1), and the names the assignment specifies are not used."
      beginning: "Some names are clear or follow the assignment, but others are generic, or the naming style is inconsistent."
      progressing: "The names the assignment specifies are followed (for example X, y, theta, alpha and lambda), and any other names are clear and use one convention throughout, with one exception."
      proficient: "The names the assignment specifies are followed (for example X, y, theta, alpha and lambda), and any other names are clear and use one convention throughout. No particular convention is required."
    - weight: 10
      description: "Use of first-draft feedback"
      preemerging: "No sign that the first-draft feedback was read, and the revision does not mention it."
      beginning: "The feedback is mentioned, but the revision changes little."
      progressing: "The revision changes things in response to the feedback, and a short note says what changed and why."
      proficient: "The revision responds to the feedback throughout, and a short reflection says what changed, what did not, and why."
tags:
  - regression
---

## Dataset Selection (for both regression and classification tasks)

For this assignment, you will work with **two datasets** — one for regression and one for classification. Each dataset should contain at least **100 samples** and at least **two input features**. For classification, a **binary** task is preferred, though a multiclass problem is acceptable. You may use publicly available datasets from reputable sources or generate your own synthetic data. Suggested sources include:  
- [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/index.php)  
- [OpenML](https://www.openml.org/)  
- [Kaggle Datasets](https://www.kaggle.com/datasets)  
- Built-in datasets from [`sklearn.datasets`](https://scikit-learn.org/stable/datasets/toy_dataset.html)  

Representative examples include:  
- **Regression:** [California Housing](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html), [Auto MPG](https://archive.ics.uci.edu/ml/datasets/auto+mpg), [Wine Quality (Regression)](https://archive.ics.uci.edu/ml/datasets/wine+quality), or a small **synthetic dataset** you generate yourself (e.g., “study hours vs exam score”).  
- **Classification:** [Breast Cancer Wisconsin](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html), [Pima Indians Diabetes](https://archive.ics.uci.edu/dataset/53/pima+indians+diabetes+database), [Titanic Survival](https://www.kaggle.com/c/titanic/data), or [Iris](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html) (restricted to two classes), or, again, a small **synthetic dataset** you generate yourself (e.g., “study hours vs receiving a passing grade”).

Do **not** select a dataset that we covered during class as a case-study; be creative!

After selecting your datasets, clearly describe their sources, the meaning of each feature, and the target variable. Construct your design matrix **`X`** (containing all predictor variables) and your target vector **`y`** (the output values or class labels). Ensure that these are clean NumPy arrays or pandas DataFrames suitable for model training.

---

## Part 1 — Linear Regression

In the **from-scratch implementation**, restrict yourself to a **linear relationship** between the input and output variables. That is, do not add squared or polynomial features and do not apply normalization or standardization. This will simplify your analysis and allow you to focus on the basic mathematics of linear regression. Construct the augmented design matrix

$$
\tilde{X} = [\mathbf{1}\;X]
$$ 

and compute the optimal parameter vector using  

$$
\boldsymbol{\theta}^* = (\tilde{X}^\top \tilde{X})^{-1}\tilde{X}^\top \mathbf{y},
$$

or equivalently solve the least squares problem with `np.linalg.lstsq` or via QR/SVD decomposition. You may also choose to implement **gradient descent** for the same model, updating the parameters using  

$$
\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \alpha\frac{2}{n}\tilde{X}^\top(\tilde{X}\boldsymbol{\theta}-\mathbf{y}),
$$

where <span>\\(\alpha\\)</span> is the learning rate. Report your model’s **loss curve** (mean squared error versus iteration) for the gradient descent approach to show convergence behavior, and report what value of your **learning rate** <span>\\(\alpha\\)</span> gave you the best loss curve (be sure to try several!).

For the **library-based implementation**, use `sklearn.linear_model.LinearRegression`. If your dataset exhibits nonlinear trends, you should **extend** your feature matrix by including scaled polynomial terms such as `x**2`, `x**3`, or interaction features generated via `PolynomialFeatures` from `sklearn.preprocessing`. Include an option in your code to apply normalization using a **Scaler pipeline** (e.g., `StandardScaler` or `MinMaxScaler`) and to toggle normalization **on or off**. Experiment with both configurations and discuss how feature scaling affects convergence and generalization. Finally, add an option to fit your model using **Ridge** and/or **Lasso** regularization. Run your analysis using each configuration — Ridge alone, Lasso alone, both together, and neither — and compare their effects on model coefficients, training and testing RMSE, and overall fit quality.

Your linear regression section should include:  
- The fitted model parameters and predictions.  
- Train and test **RMSE** and **R²** (**coefficient of determination**) values within your training set and your testing set (be sure to split them into distinct sets, and don't train on the testing set!).  
- A plot of residuals versus fitted values, with commentary on any observed structure.  
- A plot of **train/test RMSE versus regularization strength** (<span>\\(\lambda\\)</span>) for Ridge and Lasso.  
- The **loss curve** from your gradient descent implementation, annotated with iteration count and convergence remarks.  

---

## Part 2 — Logistic Regression

In the **from-scratch implementation**, implement the logistic sigmoid function 

$$
\sigma(z) = 1 / (1 + e^{-z})
$$ 

and optimize the binary cross-entropy loss using gradient descent:

$$
J(\boldsymbol{\theta}) = -\frac{1}{n}\sum_i \left[y_i \log \hat{p}_i + (1 - y_i) \log (1 - \hat{p}_i)\right],
\quad
\nabla J = \frac{1}{n}X^\top(\hat{\mathbf{p}} - \mathbf{y}),
$$

where <span>\\(\hat{\mathbf{p}}\\)</span> is the vector of predicted probabilities. Ensure that you monitor convergence by tracking the loss function over iterations.  

For the **library implementation**, use `sklearn.linear_model.LogisticRegression`. Always **standardize or normalize** your features for logistic regression, as this improves numerical stability and ensures fair comparison of coefficient magnitudes. Incorporate a `Pipeline` to streamline preprocessing, including feature scaling and optional polynomial feature generation for nonlinear relationships. Allow users to toggle normalization and polynomial augmentation on or off. As with linear regression, include options to apply **Lasso (L1)** and **Ridge (L2)** regularization separately or together, and document the impact of each configuration.  

Evaluate your logistic models using a comprehensive set of metrics: **RMSE**, **F1 score**, and **ROC AUC** both within your training set and testing set (again, be sure to split them into distinct sets, and don't train on the testing set!). Generate and label a **confusion matrix** and an **ROC curve** for the binary classification case, and if your features are two-dimensional, visualize **decision regions** to illustrate model boundaries. Report performance both with and without scaling to demonstrate the importance of normalization in gradient-based optimization.

---

## What to Turn In

Submit one or two Jupyter notebooks (`.ipynb`), clearly labeled for the regression and classification tasks. Each notebook should include clean, well-commented code with narrative explanations in Markdown cells, describing your data choices, implementation steps, and evaluation results. Include plots of metrics versus hyperparameters (<span>\\(\lambda\\)</span>, <span>\\(\alpha\\)</span>) and figures showing loss curves, ROC curves, and residual analyses. Accompany your notebooks with a short, well-structured report (approximately two pages) summarizing your dataset rationale, modeling decisions, your findings on generalization, and the observed effects of regularization and normalization. Ensure reproducibility by fixing random seeds and listing software version information.

1. Submit one ZIP file on the course Learning Management System (Canvas). It holds your one or two notebooks (clearly labeled for the regression and the classification task) and your report as a PDF. Name files clearly and use the same naming convention throughout; this page requires no particular names.
2. Include a small data file only if the notebook cannot download your dataset. Do not include large datasets, virtual environments, `__pycache__`, `.ipynb_checkpoints`, or OS and IDE files (`.DS_Store`, `.idea`, `.vscode`). If you submit a Git repository, add a `.gitignore` for them.
