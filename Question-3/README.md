# Question 3 — Predicting the closing level

## Objective

Classify the station's 6:00 p.m. level as `Low`, `Mid` or `High` from the six permitted 8:00 a.m. inputs. The operational question is whether the evidence justifies a more complex SVM for the less common `High` class, while controlling false van warnings.

The assignment's level definitions are:

| Class | Bikes at 6 p.m. | Usual action |
|---|---:|---|
| Low | 0–7 | Bring bikes |
| Mid | 8–32 | Leave in place |
| High | 33–40 | Move bikes |

## Method implemented

The script uses a support vector machine (SVM) and compares three kernel families:

- Linear
- Polynomial (degrees 2 and 3 in the search)
- Radial basis function (RBF)

It evaluates candidate settings using repeated stratified cross-validation on training days, with particular attention to High-class performance. The finalist comparison includes a linear model, a degree-2 polynomial model and an RBF model.

The script also separates the effect of the multiclass strategy by comparing **one-vs-rest (OvR)** and **one-vs-one (OvO)** for the same polynomial kernel configuration. It examines decision scores, support vectors, margins and violations to support the penalty-`C` discussion.

For the operational decision, it compares rules for warning the van, including largest-score selection and score cutoffs. It reports missed warnings and false alarms and traces the difficult validation day **D1755**.

## Run

From the repository root:

```bash
python Question-3/Code/q3_svm.py
```

## Outputs

- `Figures/q3_fig1.png`
- `Figures/q3_fig2.png`
- `Figures/q3_fig3.png`

The console output includes model comparisons, validation confusion matrices and class metrics, resampling summaries, multiclass comparisons, decision-rule counts and the D1755 trace.

## What to discuss in the report

- Why the selected kernels can represent plausible decision boundaries.
- Whether the improvement for High is large and stable enough to justify added complexity.
- The trade-off between finding more High days and creating more false alarms.
- How OvR and OvO differ when only the multiclass strategy changes.
- How the margin and violation cost support the selected `C`.
- Which evaluation measures reflect the operational costs, and why the final van rule is defensible.
- The limitations of the validation evidence and the consequences of changing error counts slightly.

The final SVM configuration used by Question 4 is fixed in the Question 3 script and must not be tuned on the test set.
