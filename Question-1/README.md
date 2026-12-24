# Question 1 — Similar days

## Objective

Investigate when a similar *pattern* is more useful than similar *values*. The assignment specifies validation day **D4835** and asks for a comparison of two similarity measures using morning inputs only.

## Data and target day

- Dataset: `../../data/raw/Bikes_07.csv` (resolved by the script from the repository root).
- Target: validation day `D4835`.
- Candidate matches: training days only.
- The six morning inputs are `temp`, `rain`, `wind`, `classes`, `people` and `bikes`.
- The `people` reading is missing for D4835. The main comparison therefore uses the five available features: `temp`, `rain`, `wind`, `classes` and `bikes`.

## Method

The script standardizes features using means and population standard deviations estimated from training rows. It then compares:

1. **Euclidean distance** — measures the magnitude of the difference between standardized feature vectors; smaller values indicate closer observations.
2. **Cosine similarity** — compares vector direction; values closer to 1 indicate more similar directions.

The analysis ranks training days under both measures, reports the top matches and scores, and examines how the ranking changes when the treatment of the missing reading and feature set changes. The report should explain what each measure preserves and discards, and work through at least one score using actual values.

## Run

From the repository root:

```bash
python Question-1/Code/q1_similar_days.py
```

## Outputs

The script saves:

- `Figures/fig1_profiles.png`
- `Figures/fig2_scores.png`

The plots and top-two match results should be incorporated into the Question 1 section of the final report.

## Interpretation checklist

- Explain why the missing `people` value matters for the comparison.
- Justify the selected features and training-only standardization.
- Compare the top two days and their scores under both measures.
- Explain why the ordering changes or remains stable.
- State limitations of matching one validation day to the available training days.

See the [project-wide README](../README.md) for the dataset protocol and reproducibility requirements.
