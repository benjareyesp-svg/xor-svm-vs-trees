# Why XOR breaks linear classifiers, and two ways to solve it

XOR is one of the simplest datasets you can build, four points on the corners of a square, and it still breaks a linear classifier. The label depends only on how the two features interact (same sign gives +1, different sign gives −1), so each feature on its own carries almost no information and no straight line can separate the classes.

This repo has a notebook, [`xor_svm_vs_trees.ipynb`](xor_svm_vs_trees.ipynb), that walks through why, and solves it two ways.

## Linear models fail

![Linear models on XOR](figures/02_linear_models_fail.png)

## Solution 1: SVM on the feature x₁x₂

Adding the product feature maps the classes to +1 and −1. The max-margin boundary is the hyperbola x₁x₂ = 0, with zero bias because the data is symmetric. A degree-2 polynomial kernel finds the same solution.

![Hyperbola solution](figures/03_hyperbola_solution.png)

## Solution 2: decision trees

Every root-to-leaf path is a chain of AND conditions, which captures the interaction directly. Greedy splitting makes the first split hard, so a depth-2 tree can pick a bad threshold, while a depth-4 tree recovers XOR.

![Trees by depth](figures/05_trees_by_depth.png)

## Results (test accuracy, noisy XOR)

| Model | Test accuracy |
|---|---|
| Logistic regression | 0.49 |
| Linear SVM | 0.68 |
| SVM, product kernel x₁x₂ | 1.00 |
| SVM, polynomial degree 2 | 1.00 |
| SVM, RBF | 1.00 |
| Decision tree, depth 2 | 0.66 |
| Decision tree, depth 4 | 1.00 |

## Run it

```bash
pip install numpy matplotlib scikit-learn jupyter
jupyter notebook xor_svm_vs_trees.ipynb
```
