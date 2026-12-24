# Question 2 — Predicting daily rentals

## Objective

Predict `rides`, the total rentals between 8:00 a.m. and 6:00 p.m. Compare linear and polynomial regression and investigate what prediction errors can be hidden when a model fits the middle of the data well.

## Method implemented

The script uses the six permitted morning inputs:

`temp`, `rain`, `wind`, `classes`, `people`, `bikes`.

The regression implementation:

- handles missing input values using statistics learned from the training portion of each fit;
- standardizes predictors using training-derived statistics;
- constructs polynomial feature terms;
- estimates coefficients with the normal equation;
- compares polynomial degrees using **10-fold cross-validation repeated 10 times** on training days;
- evaluates alternatives on validation data;
- uses **200 bootstrap samples** to examine variation across training samples;
- reports RMSE, MAE and signed error/bias for relevant splits and demand regions.

The script's fixed final specification is linear terms for the six inputs plus a squared term for `bikes` (`bikes^2`). The test set is reserved for final evaluation after the model is fixed.

## Run

From the repository root:

```bash
python Question-2/Code/q2_rentals.py
```

## Outputs

- `Figures/q2_fig1.png` — regression predictions and relationship with opening bike count.
- `Figures/q2_fig2.png` — cross-validation and validation error by polynomial degree.
- `Figures/q2_fig3.png` — validation behaviour of the compared regression models.

## What to discuss in the report

1. Why the chosen input variables and polynomial terms are appropriate.
2. How the middle and two demand extremes are defined, and how many observations support each region.
3. How training and held-out errors change across folds and bootstrap samples.
4. What the evidence suggests about underfitting, overfitting, bias and variance.
5. Why the final specification was selected and what evidence could change that decision.

All preprocessing within resampling must be learned from the corresponding training fold/sample. Do not use test results to choose the model.
