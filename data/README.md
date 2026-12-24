# Dataset documentation

## Source file

The project uses the supplied `Bikes_07.csv` file, stored at:

```text
data/raw/Bikes_07.csv
```

The file represents **1,500 simulated days** for one campus bike station with a capacity of **40 bikes**. Each row represents one day. Morning weather and campus information is assumed to be available at 8:00 a.m.

## Data dictionary

| Role | Column | Meaning | Unit / notes |
|---|---|---|---|
| Identifier | `day` | Day identifier | Not a calendar date and not a model input |
| Split | `set` | Prescribed data partition | `train`, `valid` or `test` |
| Input | `temp` | Mean temperature | Degrees Celsius |
| Input | `rain` | Total rainfall | Millimeters |
| Input | `wind` | Mean wind speed | Kilometers per hour |
| Input | `classes` | Number of classes scheduled that day | Count |
| Input | `people` | People entering campus from 7:00 to 8:00 a.m. | Count |
| Input | `bikes` | Bikes at the station at 8:00 a.m. | Count |
| Target | `rides` | Total rentals from 8:00 a.m. to 6:00 p.m. | Count |
| Target | `level` | Station bike level at 6:00 p.m. | `Low`, `Mid` or `High` |

Only the six columns marked **Input** may be used as model predictors. The target columns are outcomes, not morning predictors. A blank cell indicates a missing reading; zero is a valid recorded value.

## Prescribed data split

| Partition | Days | Intended use |
|---|---:|---|
| Training | 900 | Fit models and learn preprocessing parameters |
| Validation | 300 | Compare alternatives and select models/rules |
| Test | 300 | Evaluate the final fixed models once |

The split supplied in the CSV must be retained so that methods are compared on the same days.

## Data-handling principles

- Learn imputation values, means, standard deviations and other preprocessing statistics from the relevant training rows only.
- During cross-validation or repeated sampling, refit preprocessing within each training fold/sample; do not calculate it using the held-out fold.
- Keep missing values distinct from measured zeros.
- Do not use the `day` identifier as a predictive feature.
- Do not use `rides` or `level` as inputs when predicting either target.

## Files and generated data

- `raw/`: original supplied dataset; retain it unchanged.
- `processed/`: reserved for documented derived datasets, if needed. The question scripts currently read directly from the raw CSV.

Do not publish the dataset unless course and data-sharing permissions allow redistribution.
