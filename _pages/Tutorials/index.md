---
layout: textbook
tags: [tutorials]
permalink: /Tutorials/
title: "CS477: Tutorials Shelf"

info:
  numbering: false
  contents: false
---

These tutorials are the worked companions to the class decks and the assignments. Each one carries a by-hand
example, the same idea in code with its real output, and a small change to try. They are optional; the assignments point to the
ones they build on.

## The Worked Paths

- [Hidden Markov Models](HiddenMarkovModels): the umbrella model, Viterbi and forward-backward by hand, then
  `hmmlearn`'s `CategoricalHMM` and `GaussianHMM`.
- [Reinforcement Learning](ReinforcementLearning): a three-state corridor, value iteration and Q-learning by hand,
  then Gymnasium.
- [Genetic Algorithms](GeneticAlgorithms): hill climbing, one generation, PMX and OX on a five-city tour, then DEAP.
- [Bayesian Updates](BayesianUpdates): the Beta and Gaussian updates by hand, a posterior predictive check.
- [Search on Graphs](SearchOnGraphs): BFS, DFS, uniform-cost and A* on one small graph.
- [Minimax and Alpha-Beta](MinimaxAlphaBeta): a small game tree, the cutoff, and the Python versions.
- [Probability and Bayes' Rule](ProbabilityAndBayes): conditional probability, a head-count posterior, a second test.
- [MDPs and Bandits](MDPsAndBandits): a two-state MDP, value iteration, and one UCB1 step.
- [Logic and Forward Chaining](LogicAndForwardChaining): a truth table, a Horn-clause fixpoint, one FOL sentence.
- [Data and Features](DataAndFeatures): a weighted-sum score, a train/test split, and a least-squares fit.
- [Bayes Estimators, Likelihood Ratios and the Kalman Filter](BayesEstimators): one small update of each by hand.
- [Gradient Checking and Elastic Net](GradientCheckElasticNet): a gradient by hand, the numerical check, then ridge and
  lasso together.
- [Decision Trees](DecisionTrees): one information gain by hand, the scikit-learn tree, and a depth chosen by validation.
- [The Perceptron](Perceptron): one update by hand, two clusters, and the XOR failure.
- [SVMs in Practice](SvmInPractice): one margin by hand, support vectors, and a grid search.
- [Neural Networks](NeuralNetworks): one gradient by hand, a finite-difference check, and the OR function.
- [Convolution and Recurrence](CnnRnn): one filter and three recurrent steps by hand.
- [Generative Adversarial Networks](Gan): both losses by hand and a two-mode toy problem.
- [Transformers, LLMs and RAG](LlmsRag): attention by hand, a small tokenizer, and nearest-chunk retrieval.
- [Explainable and Responsible AI](ExplainableFairness): Shapley values, demographic parity, and a stability check.

## Where They Sit

Each assignment links the tutorial it needs at the step where it is needed: the HMM assignment links the Hidden
Markov Models tutorial, the RL assignment links the Reinforcement Learning tutorial, the GA assignment links the
Genetic Algorithms tutorial, and the Bayesian Inference assignment links the Bayesian Updates tutorial. The class
decks carry the in-class sequence and the small checks.
