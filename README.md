# Campus Bike Rentals: Data Mining and Demand Prediction

A reproducible data-mining project studying rental demand and the 6 p.m. closing level of a university bike-sharing station.

**Course project:** Data Mining — Project 07  
**Institution:** Shahid Bahonar University of Kerman  
**Instructor:** Dr. Najme Mansouri  
**Provider:** Amir Mohammad Sharafaddini

## Project overview

The station has a capacity of 40 bikes. Using information available at 8:00 a.m., the project addresses two operational decisions:

1. **Rental-demand estimation:** predict the number of rentals between 8:00 a.m. and 6:00 p.m. to support staff planning.
2. **Closing-level prediction:** classify the station's bike level at 6:00 p.m. to help determine whether the service van should bring bikes, leave the station as it is, or move bikes elsewhere.

The closing-level categories are defined by the assignment:

| Level | Bikes at 6 p.m. | Usual operational response |
|---|---:|---|
| Low | 0–7 | Bring bikes to the station |
| Mid | 8–32 | Leave bikes in place |
| High | 33–40 | Move bikes to make space |

A wrong van warning can waste a trip, while a missed warning can leave the station short of bikes or without enough capacity.

## Dataset

The supplied `Bikes_07.csv` contains 1,500 simulated days from one station. The prescribed split is retained:

| Split | Number of days | Role |
|---|---:|---|
| Train | 900 | Data preparation and model fitting |
| Validation | 300 | Model comparison and decision selection |
| Test | 300 | One-time evaluation of the fixed final models |

The six permitted morning inputs are `temp`, `rain`, `wind`, `classes`, `people`, and `bikes`. The prediction targets are `rides` and `level`. The `day` identifier is not a predictive input. Missing readings are distinct from recorded zero values.

See [data/README.md](data/README.md) for the data dictionary and handling principles.

## Repository structure

```text
.
├── data/
│   ├── raw/                 # Original Bikes_07.csv
│   └── processed/           # Optional derived data (not the source of truth)
├── Question-1/
│   ├── Code/                # Similar-day analysis
│   └── Figures/             # Question 1 plots
├── Question-2/
│   ├── Code/                # Rental regression models
│   └── Figures/             # Question 2 plots
├── Question-3/
│   ├── Code/                # SVM classification and van decision analysis
│   └── Figures/             # Question 3 plots
├── Question-4/
│   ├── Code/                # Joint final-model evaluation
│   ├── Figures/             # Question 4 plots
│   └── Results/             # Test-day prediction output
└── Final-Report/            # Final DOCX/PDF report
```

## Questions and methods

- **[Question 1 — Similar days](Question-1/README.md):** compare Euclidean distance and cosine similarity for validation day D4835, using morning inputs and training-derived standardization.
- **[Question 2 — Rental prediction](Question-2/README.md):** compare linear and polynomial regression, use repeated 10-fold cross-validation, examine bias/variance and demand regions, and fix a final regression model.
- **[Question 3 — Closing-level prediction](Question-3/README.md):** compare linear, polynomial and RBF SVM alternatives; examine one-vs-rest and one-vs-one classification; evaluate class errors and van-warning rules.
- **[Question 4 — Joint evaluation](Question-4/README.md):** evaluate the fixed rental and level models on the 300 test days and investigate the assignment's specified days and counterexamples.

Each question's README documents its scope, script, outputs and execution command.

## Setup

Python 3.10 or later is recommended. Install the project dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

Run a question script from the repository root:

```bash
python Question-1/Code/q1_similar_days.py
python Question-2/Code/q2_rentals.py
python Question-3/Code/q3_svm.py
python Question-4/Code/q4_final.py
```

The scripts resolve the dataset and output folders relative to their own file locations; the current working directory should therefore not affect those paths. Generated figures are written to the corresponding `Figures/` directory. Question 4 writes its test prediction table to `Question-4/Results/q4_test.csv`.

## Reproducibility and evaluation protocol

- Preserve the supplied train/validation/test assignments.
- Fit preprocessing quantities (such as imputation values and scaling parameters) on training data only, and apply those fitted values to validation/test data.
- Use validation results to compare alternatives and choose the final models and decision rules.
- Keep the final models fixed before the test evaluation; do not use test results to tune them.
- Use only the six permitted morning inputs for prediction. Do not use `rides` or `level` as predictors.
- Report numerical evidence, plots, settings, limitations and the relevant day IDs.

## Deliverables

The assignment requests one written report in DOCX or PDF format containing answers to all four questions, with plots, tables, calculations, settings, errors and confusion matrices placed near the explanations they support. Code and notebooks are not part of the written report submission. A screen-recorded explanation of no more than 10 minutes is also required by the assignment.

The final written report belongs in [Final-Report/](Final-Report/).

## Notes

This repository is an academic project. The dataset is simulated and conclusions should be interpreted within the scope of the supplied station and assignment. Confirm that redistribution of the course dataset and project materials is permitted before making the repository public.
