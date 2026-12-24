# Question 4 — Checking both predictions

## Objective

Evaluate the two fixed prediction tasks together on all **300 test days**:

1. Predict daily rentals (`rides`).
2. Predict the 6:00 p.m. closing level (`level`).

The assignment asks how much of the closing level can be recovered from the opening bike count and rental total, and requires detailed examination of **D2884** and **D9923**, a counterexample pattern, and an operational recommendation.

## Fixed models

Question 4 reconstructs the final specifications selected earlier:

- **Rental regression:** six linear morning-input terms plus `bikes^2`, fitted with the normal equation.
- **Closing-level classifier:** degree-2 polynomial SVM, one-vs-rest, with `C=1`, `gamma=1/6` and `coef0=1`.

Preprocessing statistics are learned from training rows. The supplied train/validation/test split is retained. The test set is used for final evaluation, not model selection.

## Analysis

The script reports regression test errors, a classification confusion matrix and predictions for the two specified days. It then uses actual rentals **after the level predictions have been made** to examine the relationship between opening bikes, rentals and the closing level. It also examines counterexample patterns and compares additional diagnostic groupings.

This sequencing matters: actual `rides` is an outcome observed during the day, not an 8:00 a.m. input available to the classifier.

## Run

From the repository root:

```bash
python Question-4/Code/q4_final.py
```

## Outputs

- `Figures/q4_fig1.png`
- `Figures/q4_fig2.png`
- `Results/q4_test.csv` — test-day actual and predicted values for `rides` and `level`.

The script creates the `Figures` and `Results` directories if they do not already exist.

## Report requirements

- Present both predictions and both actual outcomes for D2884 and D9923.
- Explain what opening bikes and actual rentals imply about the closing count and returns, while stating what remains unknown.
- Define a counterexample pattern, count it in the test set and show a third day that fits or comes closest.
- Give a practical recommendation and identify the weakest part of the argument.
- Report test errors and the classification confusion matrix with actual and predicted class labels.

The final model specifications should remain unchanged during this evaluation.
