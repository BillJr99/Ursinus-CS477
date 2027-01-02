---
layout: assignment
permalink: Assignments/BayesianInference
title: "Assignment: Bayesian Inference and Naïve Bayes - From Scratch and with Libraries"

info:
  points: 100
  goals:
    - Develop conceptual and computational fluency with Bayesian inference for simple models.
    - Implement Bayesian updating and posterior prediction from scratch with clear math.
    - Apply Naïve Bayes for classification on a small dataset; compare MAP/MLE estimates.
    - Perform posterior predictive checks and discuss calibration, robustness, and priors.
  purpose: "To connect Bayes' rule to working models: you will update beliefs with conjugate priors, check a model against its own predictions, and build a Naïve Bayes classifier from scratch and with scikit-learn."
  tilt:
    task: "Implement two conjugate Bayesian models and Naïve Bayes from scratch, compare with libraries, test how much the prior and smoothing matter, then design one Bayesian problem of your own."
    criteria: "I look for code that matches hand-checked values, figures you explain in words, honest sensitivity checks, and modeling choices you can defend."
  concepts:
    - Bayes' rule, prior/likelihood/posterior, evidence
    - Conjugacy (Beta-Binomial, Gaussian-Gaussian)
    - Posterior predictive distributions
    - Naïve Bayes (Bernoulli/Multinomial) with smoothing as MAP estimation
    - Calibration and posterior predictive checks
  tasks:
    - Implement Beta-Binomial and Gaussian-Gaussian updating and prediction.
    - Build a Naïve Bayes classifier (from scratch) for a toy text dataset.
    - Use scikit-learn to reproduce and compare results; analyze differences.
    - Conduct sensitivity analyses over priors and smoothing.
  first_draft:
    description: "A short first draft, scored 1 to 3 in each category. Submit it by its due date and use the feedback in your final draft."
    rubric:
      - description: "Stages 1 and 2 from scratch"
        one: "The Beta-Binomial and Gaussian code do not run yet."
        two: "One conjugate update runs, but the other is missing or wrong."
        three: "Both conjugate updates run with posterior means, predictives and a first plot."
      - description: "Naive Bayes started"
        one: "No Naive Bayes code yet."
        two: "A counting step or class priors exist, but no prediction runs."
        three: "A from-scratch Naive Bayes runs on the toy corpus with smoothing."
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
    - weight: 6
      description: "Stage 1: Beta-Binomial update, posterior mean, MAP and predictive from scratch"
      preemerging: "Your Beta-Binomial code (update, posterior mean, MAP and posterior predictive) is incomplete or does not run."
      beginning: "Your Beta-Binomial code (update, posterior mean, MAP and posterior predictive) runs but its results do not agree with hand-computed values for a small k and n, or the answer is hardcoded."
      progressing: "Your Beta-Binomial code (update, posterior mean, MAP and posterior predictive) runs and its results agree with hand-computed values for a small k and n, with one small defect or missing check."
      proficient: "Your Beta-Binomial code (update, posterior mean, MAP and posterior predictive) runs, its results agree with hand-computed values for a small k and n, and your submission shows how you verified it."
    - weight: 4
      description: "Stage 1: prior sensitivity at small n"
      preemerging: "The figure comparing posteriors for (1,1), (2,2) and (5,5) with n=10 is missing, or has no axis labels or legend."
      beginning: "The figure comparing posteriors for (1,1), (2,2) and (5,5) with n=10 is labeled but does not show how the prior shifts the posterior."
      progressing: "The figure comparing posteriors for (1,1), (2,2) and (5,5) with n=10 is labeled and shows how the prior shifts the posterior, with one unclear part."
      proficient: "The figure comparing posteriors for (1,1), (2,2) and (5,5) with n=10 is labeled, shows how the prior shifts the posterior, and your write-up refers to it."
    - weight: 6
      description: "Stage 2: Gaussian-Gaussian posterior and predictive, and the mean moving from mu0 to the sample mean"
      preemerging: "Your Gaussian-Gaussian code (posterior and predictive) is incomplete or does not run."
      beginning: "Your Gaussian-Gaussian code (posterior and predictive) runs but its results do not agree with the precision-weighted mean, shown moving from mu0 toward the sample mean as n grows, or the answer is hardcoded."
      progressing: "Your Gaussian-Gaussian code (posterior and predictive) runs and its results agree with the precision-weighted mean, shown moving from mu0 toward the sample mean as n grows, with one small defect or missing check."
      proficient: "Your Gaussian-Gaussian code (posterior and predictive) runs, its results agree with the precision-weighted mean, shown moving from mu0 toward the sample mean as n grows, and your submission shows how you verified it."
    - weight: 5
      description: "Stage 3: posterior predictive checks"
      preemerging: "Your posterior predictive check code (replicated datasets, a summary statistic and its p-value) is incomplete or does not run."
      beginning: "Your posterior predictive check code (replicated datasets, a summary statistic and its p-value) runs but its results do not agree with an interpretation of what an extreme p-value means, or the answer is hardcoded."
      progressing: "Your posterior predictive check code (replicated datasets, a summary statistic and its p-value) runs and its results agree with an interpretation of what an extreme p-value means, with one small defect or missing check."
      proficient: "Your posterior predictive check code (replicated datasets, a summary statistic and its p-value) runs, its results agree with an interpretation of what an extreme p-value means, and your submission shows how you verified it."
    - weight: 7
      description: "Stage 4.1: Naive Bayes from scratch with add-alpha smoothing and the spam versus ham corpus"
      preemerging: "Your from-scratch classifier (class priors, add-alpha word probabilities, log-space prediction) on the toy and spam corpora is incomplete or does not run."
      beginning: "Your from-scratch classifier (class priors, add-alpha word probabilities, log-space prediction) on the toy and spam corpora runs but its results do not agree with alpha values 0.1, 1.0 and 2.0, with the effect on precision and recall discussed, or the answer is hardcoded."
      progressing: "Your from-scratch classifier (class priors, add-alpha word probabilities, log-space prediction) on the toy and spam corpora runs and its results agree with alpha values 0.1, 1.0 and 2.0, with the effect on precision and recall discussed, with one small defect or missing check."
      proficient: "Your from-scratch classifier (class priors, add-alpha word probabilities, log-space prediction) on the toy and spam corpora runs, its results agree with alpha values 0.1, 1.0 and 2.0, with the effect on precision and recall discussed, and your submission shows how you verified it."
    - weight: 5
      description: "Stage 4.2: scikit-learn Naive Bayes compared with your version"
      preemerging: "Your discussion of the scikit-learn comparison (matching or differing predictions, the confusion matrix, and the bias-variance effect of alpha) is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the scikit-learn comparison (matching or differing predictions, the confusion matrix, and the bias-variance effect of alpha) describes your results but does not tie them to a plot, table or number from your run."
      progressing: "Your discussion of the scikit-learn comparison (matching or differing predictions, the confusion matrix, and the bias-variance effect of alpha) cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of the scikit-learn comparison (matching or differing predictions, the confusion matrix, and the bias-variance effect of alpha) cites specific results, explains the cause, and says what you would change or test next."
    - weight: 4
      description: "Stage 4.2b: breast cancer base rate and calibration"
      preemerging: "The reliability curve or decile calibration figure is missing, or has no axis labels or legend."
      beginning: "The reliability curve or decile calibration figure is labeled but does not show how the base rate changes the posterior."
      progressing: "The reliability curve or decile calibration figure is labeled and shows how the base rate changes the posterior, with one unclear part."
      proficient: "The reliability curve or decile calibration figure is labeled, shows how the base rate changes the posterior, and your write-up refers to it."
    - weight: 4
      description: "Stage 5: calibration and decision thresholds"
      preemerging: "Your calibration and threshold discussion is a sentence or two with no evidence from your own results."
      beginning: "Your calibration and threshold discussion describes your results but does not tie them to a plot, table or number from your run."
      progressing: "Your calibration and threshold discussion cites specific numbers or plots from your run and explains the cause."
      proficient: "Your calibration and threshold discussion cites specific results, explains the cause, and says what you would change or test next."
    - weight: 5
      description: "Stage 6: sensitivity and robustness"
      preemerging: "Your discussion of the three analyses (Beta prior sensitivity, heavy-tailed re-simulation with a posterior predictive check, and a Naive Bayes smoothing grid with the best alpha) is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the three analyses (Beta prior sensitivity, heavy-tailed re-simulation with a posterior predictive check, and a Naive Bayes smoothing grid with the best alpha) describes your results but does not tie them to a plot, table or number from your run."
      progressing: "Your discussion of the three analyses (Beta prior sensitivity, heavy-tailed re-simulation with a posterior predictive check, and a Naive Bayes smoothing grid with the best alpha) cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of the three analyses (Beta prior sensitivity, heavy-tailed re-simulation with a posterior predictive check, and a Naive Bayes smoothing grid with the best alpha) cites specific results, explains the cause, and says what you would change or test next."
    - weight: 7
      description: "Stage 7: creative mini-project model, posterior and predictive check"
      preemerging: "Your Stage 7 code (the stated model, the posterior computation and a posterior predictive diagnostic) is incomplete or does not run."
      beginning: "Your Stage 7 code (the stated model, the posterior computation and a posterior predictive diagnostic) runs but its results do not agree with a library check (scipy or similar), or the answer is hardcoded."
      progressing: "Your Stage 7 code (the stated model, the posterior computation and a posterior predictive diagnostic) runs and its results agree with a library check (scipy or similar), with one small defect or missing check."
      proficient: "Your Stage 7 code (the stated model, the posterior computation and a posterior predictive diagnostic) runs, its results agree with a library check (scipy or similar), and your submission shows how you verified it."
    - weight: 5
      description: "Stage 7: model choice, prior sensitivity, decision and limitations"
      preemerging: "Your discussion of the required evaluation (justified likelihood and priors, a prior sensitivity analysis, a decision under a stated loss or threshold, and honest limitations) is a sentence or two with no evidence from your own results."
      beginning: "Your discussion of the required evaluation (justified likelihood and priors, a prior sensitivity analysis, a decision under a stated loss or threshold, and honest limitations) describes your results but does not tie them to a plot, table or number from your run."
      progressing: "Your discussion of the required evaluation (justified likelihood and priors, a prior sensitivity analysis, a decision under a stated loss or threshold, and honest limitations) cites specific numbers or plots from your run and explains the cause."
      proficient: "Your discussion of the required evaluation (justified likelihood and priors, a prior sensitivity analysis, a decision under a stated loss or threshold, and honest limitations) cites specific results, explains the cause, and says what you would change or test next."
    - weight: 8
      description: "Stage 7: technical completeness and insight"
      preemerging: "The model statement, posterior computation and posterior predictive check are mostly missing or wrong, and the discussion does not explain your modeling choices or limitations."
      beginning: "The model statement, posterior computation and posterior predictive check are present but have errors or gaps, and the discussion lists choices without defending them or naming limitations."
      progressing: "The model statement, posterior computation and posterior predictive check are correct with one small gap, and the discussion defends most modeling choices and names one limitation."
      proficient: "The model statement, posterior computation and posterior predictive check are correct and complete, and the discussion defends each modeling choice, interprets the results clearly, and honestly states the limitations."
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
      beginning: "Some comments or notes, but a reader cannot tell what each stage does or how to run it."
      progressing: "Code has docstrings or comments on each function, markdown notes explain each stage, and seeds, hyperparameters and library versions are listed, with one gap."
      proficient: "Code has docstrings or comments on each function, markdown notes explain each stage, seeds, hyperparameters and library versions are listed, and a reader can run it from the instructions alone."
    - weight: 3
      description: "All required files included"
      preemerging: "More than half of the items in What to Turn In are missing."
      beginning: "One or two required items are missing, empty, or will not open."
      progressing: "Every required item is present and opens, but one is incomplete."
      proficient: "Every item in What to Turn In is present, opens, and is complete: the notebook or scripts (Beta-Binomial, Gaussian-Gaussian and Naive Bayes, from scratch and with scikit-learn), the plots and tables, the 2 to 3 page report, and your seed and preprocessing notes."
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
      preemerging: "Files and code have default or unclear names (Untitled.ipynb, final2.py, x1), and the names the starter code uses are not kept."
      beginning: "Some names are clear or follow the starter code, but others are generic, or the naming style is inconsistent."
      progressing: "The names in the starter code are kept (for example alpha, beta, mu0, tau0_sq and the function names), and any other names are clear and use one convention throughout, with one exception."
      proficient: "The names in the starter code are kept (for example alpha, beta, mu0, tau0_sq and the function names), and any other names are clear and use one convention throughout. No particular convention is required for your files."
    - weight: 10
      description: "Use of the feedback on your first draft"
      preemerging: "No sign that the first-draft feedback was read, and the revision does not mention it."
      beginning: "The feedback is mentioned, but the revision changes little."
      progressing: "The revision changes things in response to the feedback, and a short note says what changed and why."
      proficient: "The revision responds to the feedback throughout, and a short reflection says what changed, what did not, and why."
tags:
  - ai
  - bayesian
  - probabilistic-models
  - classification
---

## What to Do

We will do two Bayesian updates, test a model against its own predictions, build Naïve Bayes twice (from scratch and with scikit-learn), and then design a small Bayesian problem of your own. Use one notebook, fix every random seed, and note your library versions. Answer each checkpoint in your report. The [Bayesian updates tutorial]({{ site.baseurl }}/Tutorials/BayesianUpdates) works the Beta and Gaussian updates by hand before you code them.

### Stage 0: Set up

```python
import numpy as np
from dataclasses import dataclass
from typing import Tuple

# Libraries for later stages
import scipy.stats as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
np.set_printoptions(precision=4, suppress=True)
```

### Stage 1: Beta-Binomial from scratch

Take a coin with unknown bias <span>\\(\theta\\)</span>. With a prior <span>\\(\theta \sim \mathrm{Beta}(\alpha, \beta)\\)</span> and <span>\\(k\\)</span> successes in <span>\\(n\\)</span> trials, the posterior is

$$
\theta \mid k,n \sim \mathrm{Beta}(\alpha + k,\; \beta + n - k).
$$

The posterior mean, the MAP value (for <span>\\(\alpha,\beta>1\\)</span>) and the chance that the next trial succeeds are

$$
\mathbb{E}[\theta \mid k,n] = \frac{\alpha + k}{\alpha + \beta + n},\quad
\theta_{\mathrm{MAP}} = \frac{\alpha + k - 1}{\alpha + \beta + n - 2},\quad
p(X_{n+1}=1 \mid k,n) = \mathbb{E}[\theta \mid k,n].
$$

1. Run the class below. Pick a small <span>\\(k\\)</span> and <span>\\(n\\)</span>, compute the three values by hand, and check the code agrees.
2. Plot the posteriors for <span>\\((\alpha,\beta) \in \{(1,1), (2,2), (5,5)\}\\)</span> with <span>\\(n=10\\)</span> on one labeled set of axes. **Checkpoint:** how far does each prior pull the posterior?

```python
@dataclass
class BetaBinomial:
    alpha: float
    beta: float
    k: int
    n: int

    def posterior_params(self) -> Tuple[float,float]:
        return self.alpha + self.k, self.beta + (self.n - self.k)

    def posterior_mean(self) -> float:
        a,b = self.posterior_params()
        return a / (a + b)

    def map_estimate(self) -> float:
        a,b = self.posterior_params()
        if a > 1 and b > 1:
            return (a - 1) / (a + b - 2)
        return np.nan  # undefined for a<=1 or b<=1

    def posterior_predictive_next(self) -> float:
        return self.posterior_mean()

bb = BetaBinomial(alpha=2.0, beta=2.0, k=30, n=50)
print("Posterior (a,b):", bb.posterior_params())
print("Posterior mean:", bb.posterior_mean())
print("MAP:", bb.map_estimate())
print("p(X_{n+1}=1 | data):", bb.posterior_predictive_next())
```

### Stage 2: Gaussian mean with known variance

Take <span>\\(X_i \sim \mathcal{N}(\mu, \sigma^2)\\)</span> with <span>\\(\sigma^2\\)</span> known and a prior <span>\\(\mu \sim \mathcal{N}(\mu_0, \tau_0^2)\\)</span>. With <span>\\(n\\)</span> observations and sample mean <span>\\(\bar{x}\\)</span>, the posterior and the predictive for a new draw are

$$
\mu \mid \mathbf{x} \sim \mathcal{N}\!\left(\frac{\mu_0/\tau_0^2 + n\bar{x}/\sigma^2}{1/\tau_0^2 + n/\sigma^2},\; \frac{1}{1/\tau_0^2 + n/\sigma^2}\right),
\qquad
X_{\mathrm{new}} \mid \mathbf{x} \sim \mathcal{N}\!\left(\mu_{\text{post}},\; \sigma^2 + \tau_{\text{post}}^2\right).
$$

**Checkpoint:** rerun the code for growing <span>\\(n\\)</span> and show the posterior mean moving from <span>\\(\mu_0\\)</span> toward <span>\\(\bar{x}\\)</span>. Which weight in the precision-weighted average grows?

```python
def gaussian_posterior(mu0, tau0_sq, sigma_sq, x):
    n = len(x); xbar = np.mean(x)
    prec0 = 1.0/tau0_sq; prec = 1.0/sigma_sq
    post_var = 1.0 / (prec0 + n*prec)
    post_mean = post_var * (prec0*mu0 + n*prec*xbar)
    return post_mean, post_var

rng = np.random.default_rng(0)
true_mu, sigma = 1.5, 1.0
x = rng.normal(true_mu, sigma, size=30)
mu_post, var_post = gaussian_posterior(mu0=0.0, tau0_sq=4.0, sigma_sq=sigma**2, x=x)
print("Posterior mean:", mu_post, "Posterior var:", var_post)
# Posterior predictive variance = sigma^2 + var_post
```

### Stage 3: Posterior predictive checks

We simulate replicated datasets and compare their summary statistics with the data we saw. Report both p-values. **Checkpoint:** what would an extreme p-value tell you here?

```python
def ppc_gaussian(mu_post, var_post, sigma_sq, T=500, n=30, rng=0):
    rng = np.random.default_rng(rng)
    sims = []
    for _ in range(T):
        mu_sim = rng.normal(mu_post, np.sqrt(var_post))
        x_new = rng.normal(mu_sim, np.sqrt(sigma_sq), size=n)
        sims.append([np.mean(x_new), np.var(x_new)])
    return np.array(sims)

sims = ppc_gaussian(mu_post, var_post, sigma_sq=sigma**2, n=len(x))
obs_stats = np.array([np.mean(x), np.var(x)])
pval_mean = (sims[:,0] <= obs_stats[0]).mean()
pval_var  = (sims[:,1] <= obs_stats[1]).mean()
print("PPC p-values (mean, var):", (pval_mean, pval_var))
```

### Stage 4: Naïve Bayes, from scratch and with scikit-learn

For word counts <span>\\(\mathbf{x}\\)</span> in class <span>\\(y \in \{0,1\}\\)</span>, the Multinomial model uses <span>\\(p(\mathbf{x}\mid y) \propto \prod_{j} \phi_{jy}^{\,x_j}\\)</span> with <span>\\(\sum_j \phi_{jy}=1\\)</span>. A Dirichlet prior <span>\\(\mathrm{Dir}(\alpha,\dots,\alpha)\\)</span> makes the MAP estimate **add-<span>\\(\alpha\\)</span> smoothing**:

$$
\hat{\phi}_{jy} = \frac{N_{jy} + \alpha}{\sum_{k=1}^d (N_{ky} + \alpha)}.
$$

**4.1 From scratch.** Start with the toy corpus, then the spam versus ham corpus.

```python
docs = [
    ("team wins match", 1), ("player scores goal", 1), ("election debate policy", 0),
    ("policy vote election", 0), ("team scores again", 1), ("debate team policy", 0)
]
corpus, y = zip(*docs); y = np.array(y)
vec = CountVectorizer()
X = vec.fit_transform(corpus).toarray()
V = X.shape[1]; alpha = 1.0

# Estimate class priors
pi = np.bincount(y) / len(y)

# Estimate class-conditional word probs with add-alpha
phi = np.zeros((2, V))
for c in [0,1]:
    counts = X[y==c].sum(axis=0)
    phi[c] = (counts + alpha) / (counts.sum() + alpha*V)

# Predict in log-space
def predict_nb(Xrow):
    logp = np.log(pi.copy())
    for c in [0,1]:
        logp[c] += (Xrow * np.log(phi[c] + 1e-12)).sum()
    return int(np.argmax(logp))

yhat = np.array([predict_nb(x) for x in X])
print("From-scratch accuracy:", (yhat==y).mean())
```

```python
sms_docs = [
    ("win cash now free entry", 1),
    ("urgent claim prize call now", 1),
    ("free tickets win now", 1),
    ("lets meet for lunch", 0),
    ("are you coming to class", 0),
    ("see you at the game", 0),
    ("free lunch offer today", 1),
    ("can we call later", 0)
]
corpus_sms, y_sms = zip(*sms_docs)
y_sms = np.array(y_sms)

vec_sms = CountVectorizer()
X_sms = vec_sms.fit_transform(corpus_sms).toarray()
V_sms = X_sms.shape[1]
alpha_sms = 1.0

# Class priors
pi_sms = np.bincount(y_sms) / len(y_sms)

# Class-conditional word probabilities (add-alpha smoothing)
phi_sms = np.zeros((2, V_sms))
for c in [0, 1]:
    counts = X_sms[y_sms == c].sum(axis=0)
    phi_sms[c] = (counts + alpha_sms) / (counts.sum() + alpha_sms * V_sms)

def predict_nb_sms(xrow):
    logp = np.log(pi_sms.copy())
    for c in [0, 1]:
        logp[c] += (xrow * np.log(phi_sms[c] + 1e-12)).sum()
    return int(np.argmax(logp))

yhat_sms = np.array([predict_nb_sms(x) for x in X_sms])
print("From-scratch SMS spam/ham accuracy:", (yhat_sms == y_sms).mean())
```

**Checkpoint:** vary <span>\\(\alpha \in \{0.1, 1.0, 2.0\}\\)</span> on the spam corpus. Which class gains most? Discuss the effect on precision and recall for spam (rare tokens such as "win" and "free" matter).

**4.2 With scikit-learn.** Compare the library's predictions and confusion matrix with yours.

```python
Xtr, Xte, ytr, yte = train_test_split(corpus, y, test_size=0.4, random_state=0, stratify=y)
vec = CountVectorizer()
XtrB = vec.fit_transform(Xtr)
XteB = vec.transform(Xte)

clf = MultinomialNB(alpha=1.0)
clf.fit(XtrB, ytr)
yhat_sk = clf.predict(XteB)
print(classification_report(yte, yhat_sk, digits=3))

# Confusion matrix
cm = confusion_matrix(yte, yhat_sk)
ConfusionMatrixDisplay(cm, display_labels=["class 0","class 1"]).plot()
plt.title("Naïve Bayes - Confusion Matrix")
plt.show()
```

**Checkpoint:** vary <span>\\(\alpha\\)</span> again and discuss the bias-variance trade-off.

**4.2b Base rates on a medical test.** Let <span>\\(Y{=}1\\)</span> be malignant. The base rate <span>\\(\pi = \Pr(Y{=}1)\\)</span> shifts the posterior even when the evidence is strong. Run the code, draw a **reliability curve** (or compare predicted probabilities by decile), and say how the base rate shows up. Optional: compute PPV and NPV at several thresholds and show how changing <span>\\(\pi\\)</span> moves them.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.calibration import CalibratedClassifierCV
import numpy as np

data = load_breast_cancer()
X_med = data.data
y_med = data.target  # 0=malignant, 1=benign in sklearn; flip to make 1=malignant
y_med = 1 - y_med

Xtr_m, Xte_m, ytr_m, yte_m = train_test_split(X_med, y_med, test_size=0.3, random_state=0, stratify=y_med)

# BernoulliNB assumes binary features; MultinomialNB assumes counts.
# For continuous features, GaussianNB is more appropriate:
from sklearn.naive_bayes import GaussianNB
gnb = GaussianNB()
gnb.fit(Xtr_m, ytr_m)
yhat_m = gnb.predict(Xte_m)
print(classification_report(yte_m, yhat_m, digits=3))

# Calibration (Platt scaling via sigmoid) for better probability estimates
cal_gnb = CalibratedClassifierCV(GaussianNB(), method="sigmoid", cv=5)
cal_gnb.fit(Xtr_m, ytr_m)
probs = cal_gnb.predict_proba(Xte_m)[:, 1]  # P(Y=1 | X)
print("Base rate (train) π:", ytr_m.mean())
print("Predicted P(Y=1) mean:", probs.mean())
```

### Stage 5: Calibration and decision thresholds

Decision scores should be calibrated, but the independence assumption in Naïve Bayes often hurts that. In your report, discuss how moving the threshold changes precision and recall. Isotonic or Platt scaling on a validation set is optional.

### Stage 6: Sensitivity and robustness

1. **Prior sensitivity.** Use your Stage 1 figure for <span>\\((1,1)\\)</span>, <span>\\((2,2)\\)</span> and <span>\\((5,5)\\)</span> with <span>\\(n=10\\)</span>, and discuss what it shows.
2. **Misspecification.** Re-simulate the Gaussian data from a heavy-tailed distribution and repeat the Stage 3 check. What changes?
3. **Smoothing.** Grid over <span>\\(\alpha\\)</span>, evaluate accuracy, and report the best value. Discuss overfitting and underfitting.

### Stage 7: Design and solve a Bayesian problem

Pick **one** option below (or propose your own) and build it end to end. You need a clear goal, a model (likelihood, prior, any hierarchy), a posterior (analytic or approximate), a posterior predictive check, and a decision or interpretation. Reuse your earlier functions, then validate the result with a library such as `scipy` (or `pymc`).

**Option A: Bayesian A/B testing with sequential stopping.** Two conversion rates <span>\\(\theta_A, \theta_B\\)</span> get independent <span>\\(\mathrm{Beta}(\alpha_0,\beta_0)\\)</span> priors, so each posterior is <span>\\(\mathrm{Beta}(\alpha_0 + k_g,\; \beta_0 + n_g - k_g)\\)</span>. Compute <span>\\(\Pr(\theta_A > \theta_B \mid \text{data})\\)</span>, recommend a variant above a threshold such as <span>\\(0.95\\)</span>, and add sequential stopping.

<!-- run: id=cs477-asmt-bayesian-9 viz=env -->
```python
import numpy as np
from numpy.random import default_rng
rng = default_rng(0)

def post_params(alpha0, beta0, k, n):
    return alpha0 + k, beta0 + (n - k)

def prob_A_better(alphaA, betaA, alphaB, betaB, draws=200_000, seed=0):
    rng = default_rng(seed)
    thA = rng.beta(alphaA, betaA, size=draws)
    thB = rng.beta(alphaB, betaB, size=draws)
    return float((thA > thB).mean())

# Example scaffold
alpha0, beta0 = 1.0, 1.0
kA, nA = 45, 400
kB, nB = 62, 420
aA, bA = post_params(alpha0, beta0, kA, nA)
aB, bB = post_params(alpha0, beta0, kB, nB)
p = prob_A_better(aA, bA, aB, bB)
print("Pr(theta_A > theta_B | data) =", round(p, 4))
# Add: sequential data accumulation and stopping rule at p > 0.95.
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-asmt-bayesian-9) <!-- code-viz link -->

Check that the observed lift is plausible under the posterior predictive. Answer: (1) How sensitive is the recommendation to the prior? (2) With an asymmetric loss, such as a false-win cost <span>\\(\lambda\\)</span>, how would the stopping threshold change?

**Option B: Gaussian change-point detection.** Detect one change point <span>\\(\tau\\)</span> in Gaussian data with known variance <span>\\(\sigma^2\\)</span>:

$$
X_t \sim \mathcal{N}(\mu_1, \sigma^2) \ \text{for } t \le \tau,
\qquad
X_t \sim \mathcal{N}(\mu_2, \sigma^2) \ \text{for } t > \tau,
\qquad
\mu_1,\mu_2 \sim \mathcal{N}(\mu_0, \tau_0^2),\quad
\tau \sim \text{Uniform}\{1,\ldots,T-1\}.
$$

Use conjugate updates to get the marginal likelihood for each <span>\\(\tau\\)</span> (integrating out <span>\\(\mu_1,\mu_2\\)</span>), then the posterior over <span>\\(\tau\\)</span>.

<!-- run: id=cs477-asmt-bayesian-10 viz=env -->
```python
import numpy as np

def log_marginal_mean_known_var(x, mu0, tau0_sq, sigma_sq):
    n = len(x); xbar = x.mean()
    prec0 = 1.0/tau0_sq; prec = 1.0/sigma_sq
    A = prec0 + n*prec
    B = n*xbar*prec + mu0*prec0
    # log evidence, up to constants that do not depend on the segment
    return (-0.5*n*np.log(2*np.pi*sigma_sq) - 0.5*np.log(A)
            + 0.5*B*B/A - 0.5*(x*x).sum()*prec)

def posterior_tau(x, mu0=0.0, tau0_sq=10.0, sigma_sq=1.0):
    T = len(x)
    logs = []
    for tau in range(1, T):  # split at tau
        l1 = log_marginal_mean_known_var(x[:tau], mu0, tau0_sq, sigma_sq)
        l2 = log_marginal_mean_known_var(x[tau:], mu0, tau0_sq, sigma_sq)
        logs.append(l1 + l2)
    logs = np.array(logs)
    logs -= logs.max()
    p = np.exp(logs); p /= p.sum()
    return p  # length T-1

# Example: synthesize a change
rng = np.random.default_rng(1)
x = np.r_[rng.normal(0.0, 1.0, 60), rng.normal(1.0, 1.0, 40)]
p_tau = posterior_tau(x, mu0=0.0, tau0_sq=10.0, sigma_sq=1.0)
print("MAP tau (1..T-1) =", int(np.argmax(p_tau)+1))
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-asmt-bayesian-10) <!-- code-viz link -->

Sample <span>\\(\tau, \mu_1, \mu_2\\)</span> from their posteriors, simulate sequences, and compare mean shifts with the data. Answer: (1) How does uncertainty in <span>\\(\sigma^2\\)</span> matter? (Extend with an Inverse-Gamma prior if time permits.) (2) How does the MAP <span>\\(\tau\\)</span> compare with a CUSUM or two-sample <span>\\(t\\)</span> test?

**Option C: Hierarchical Beta-Binomial with partial pooling.** Pool information across groups, such as small clinics' success rates: <span>\\(\theta_i \mid \alpha,\beta \sim \mathrm{Beta}(\alpha,\beta)\\)</span> and <span>\\(k_i \mid \theta_i \sim \mathrm{Binomial}(n_i, \theta_i)\\)</span>, with a hyperprior or empirical Bayes. The scaffold matches moments for <span>\\((\alpha,\beta)\\)</span>.

<!-- run: id=cs477-asmt-bayesian-11 viz=env -->
```python
import numpy as np

# toy data: successes k_i out of n_i
k = np.array([3, 15, 2, 20, 7, 1])
n = np.array([10, 30, 5, 40, 15, 4])

p_hat = k / n
m = p_hat.mean(); v = p_hat.var()
# moment matching for Beta: alpha,beta > 0, v = ab / ((a+b)^2 (a+b+1))
A = m*(1-m)/v - 1
alpha_hat = m*A; beta_hat = (1-m)*A
print("alpha_hat, beta_hat =", round(alpha_hat,2), round(beta_hat,2))

# group-level posteriors
alpha_post = alpha_hat + k
beta_post  = beta_hat + (n - k)
theta_post_mean = alpha_post / (alpha_post + beta_post)
print("Posterior means:", np.round(theta_post_mean, 3))
```
[Visualize this example](https://billjr99.github.io/Ursinus-CS477/viz/#cs477-asmt-bayesian-11) <!-- code-viz link -->

Answer: (1) How does no pooling (independent weak Beta priors) compare with this partial pooling? (2) Which groups shrink most toward the global mean, and why?

**Option D: Naïve Bayes with asymmetric loss and calibration.** Extend Naïve Bayes to errors that cost different amounts, <span>\\((C_{\text{FP}}, C_{\text{FN}})\\)</span>. Predict positive when <span>\\(\Pr(Y{=}1\mid x) \ge \tau^*\\)</span>, where

$$
\tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}.
$$

Use a validation set, calibrate the scores (for example isotonic regression), and report cost-sensitive metrics.

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import confusion_matrix

# Base-rate data from Stage 4.2b: 1 = malignant.
data = load_breast_cancer()
X, y = data.data, 1 - data.target
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
Xval, Xtest, yval, ytest = train_test_split(Xte, yte, test_size=0.5, random_state=0, stratify=yte)

gnb = GaussianNB().fit(Xtr, ytr)
y_score_val = gnb.predict_proba(Xval)[:, 1]
y_val = yval
y_score_test = gnb.predict_proba(Xtest)[:, 1]
y_test = ytest

iso = IsotonicRegression(out_of_bounds="clip")
iso.fit(y_score_val, y_val)       # fit on validation
y_score_cal = iso.transform(y_score_test)

C_FP, C_FN = 1.0, 5.0
tau = C_FP / (C_FP + C_FN)
y_pred = (y_score_cal >= tau).astype(int)

cm = confusion_matrix(y_test, y_pred)
print("Threshold tau*", round(tau, 3), "Confusion:\n", cm)
tn, fp, fn, tp = cm.ravel()
print("Expected cost:", C_FP * fp + C_FN * fn)
```

Answer: (1) How does calibration change your expected cost? (2) Sweep <span>\\(\tau\\)</span> for a decision curve: where is your operating point?

**Required for every option.** Your write-up must cover:

1. **Model choice:** justify the likelihood, priors and independence assumptions.
2. **Posterior and check:** posterior means and credible intervals, and at least one posterior predictive diagnostic.
3. **Sensitivity:** a prior sensitivity analysis for at least one parameter.
4. **Decision:** if it applies, a decision under a stated loss or threshold.

## What to Turn In

Submit one ZIP file per student on Canvas. Name files so they say whose work they are and which assignment they belong to, using the same convention as your other course files. This page requires no particular names.

1. A notebook or scripts with Beta-Binomial and Gaussian-Gaussian updates and predictions from scratch, and Naïve Bayes from scratch and with scikit-learn.
2. Plots and tables of the posterior parameters and the predictive checks.
3. A report of about 2 to 3 pages with your derivations, sensitivity analyses, calibration discussion, Stage 7 write-up and conclusions.
4. Your random seeds and a note on how you prepared the data.

Leave out downloaded datasets, model checkpoints, virtual environments, `__pycache__`, `.ipynb_checkpoints`, and OS and IDE files (`.DS_Store`, `.idea`, `.vscode`).

## How It Is Graded

The rubric has rows for each stage, three for the Stage 7 project, and rows for timing, files and first-draft feedback.

## Self-Check

- [ ] Each from-scratch function agrees with a hand-computed case or a library.
- [ ] Every figure is labeled, and the report refers to it.
- [ ] The Stage 1, 4, 5 and 6 checkpoints are answered in the report.
- [ ] Stage 7 has a stated model, a posterior, a predictive check, and a defended decision.
- [ ] The notebook runs top to bottom, and the ZIP holds only the required items.
