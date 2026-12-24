"""
Data Mining Project 07 - Question 1: Similar days (target: validation day D4835)

Two ways of finding a match, with everything else kept fixed:
  1) Euclidean distance  -> compares VALUES (how far apart two days are)
  2) Cosine similarity   -> compares PATTERN (the angle between two day-vectors)

Run from the repository root or any working directory:
    python Question-1/Code/q1_similar_days.py
"""
from pathlib import Path
import numpy as np
# vector arithmetic
import pandas as pd                 # reading and filtering the table
import matplotlib.pyplot as plt     # figures for the report

TARGET = "D4835"
# The six inputs known at 8 a.m. (targets 'rides' and 'level' are never used to match)
ALL_INPUTS = ["temp", "rain", "wind", "classes", "people", "bikes"]
# 'people' is missing for D4835, so the main comparison uses the other five
FEATURES = ["temp", "rain", "wind", "classes", "bikes"]

# ---------------------------------------------------------------- 1. Load data
ROOT = Path(__file__).resolve().parents[2]
df = pd.read_csv(ROOT / "data" / "raw" / "Bikes_07.csv")
train = df[df["set"] == "train"].set_index("day")   # only training days can be matches
target = df.set_index("day").loc[TARGET]
print("Target raw readings:\n", target[ALL_INPUTS], sep="")

# ---------------------------------------------------------------- 2. Z-score
# z = (x - mean) / std.  mean and std come from TRAINING rows only (no leakage).
# pandas skips blanks here; ddof=0 is the 1/m variance formula of the slides.
mean = train[ALL_INPUTS].mean()
std = train[ALL_INPUTS].std(ddof=0)

def prepare(features):
    """Return (training z-matrix, target z-vector) for the chosen features."""
    rows = train[features].dropna()              # keep days with every reading
    Z = (rows - mean[features]) / std[features]
    t = (target[features].astype(float) - mean[features]) / std[features]
    return Z, t

# ---------------------------------------------------------------- 3. Measures
def euclidean(Z, t):
    """sqrt(sum (x_i - y_i)^2): smaller = more similar."""
    return np.sqrt(((Z - t) ** 2).sum(axis=1))

def cosine(Z, t):
    """(x . y) / (|x| |y|): closer to 1 = more similar direction."""
    dot = Z.mul(t, axis=1).sum(axis=1)
    return dot / (np.sqrt((Z ** 2).sum(axis=1)) * np.sqrt((t ** 2).sum()))

def score_table(Z, t):
    """Both scores and the rank of every training day under each measure."""
    s = pd.DataFrame({"euclidean": euclidean(Z, t), "cosine": cosine(Z, t)})
    s["rank_euclidean"] = s["euclidean"].rank(method="min").astype(int)
    s["rank_cosine"] = s["cosine"].rank(method="min", ascending=False).astype(int)
    return s

Z, t = prepare(FEATURES)
S = score_table(Z, t)
top_e = S.nsmallest(2, "euclidean")
top_c = S.nlargest(2, "cosine")
print("\nTraining mean/std:\n", pd.DataFrame({"mean": mean, "std": std}).round(3))
print("\nComplete training days used:", len(Z))
print("\nz of target:\n", t.round(3))
print("\nTop 2 Euclidean:\n", top_e.round(5))
print("\nTop 2 Cosine:\n", top_c.round(5))

# ---------------------------------------------------------------- 4. Worked scores
# Step-by-step numbers for the best match of each method
for day in [top_e.index[0], top_c.index[0]]:
    w = pd.DataFrame({"raw_target": target[FEATURES], "raw_day": train.loc[day, FEATURES],
                      "z_target": t, "z_day": Z.loc[day]})
    w["sq_diff"] = (w.z_target - w.z_day) ** 2       # term of Euclidean
    w["product"] = w.z_target * w.z_day              # term of the dot product
    print(f"\nWorked example {day}:\n", w)
    print("sum sq_diff =", w.sq_diff.sum(), " distance =", np.sqrt(w.sq_diff.sum()))
    print("dot =", w["product"].sum(), " |target| =", np.linalg.norm(t),
          " |day| =", np.linalg.norm(Z.loc[day]),
          " cosine =", S.loc[day, "cosine"])

# ---------------------------------------------------------------- 5. Missing value check
# Alternative: fill every blank with a TRAINING statistic and use all six inputs.
# temp is symmetric -> mean; the other columns -> median.
fill = train[ALL_INPUTS].median()
fill["temp"] = mean["temp"]
filled = train[ALL_INPUTS].fillna(fill)
m6, s6 = filled.mean(), filled.std(ddof=0)           # rescale the filled training set
Z6 = (filled - m6) / s6
t6 = (target[ALL_INPUTS].astype(float).fillna(fill) - m6) / s6
S6 = score_table(Z6, t6)
print("\nFilled value of people:", fill["people"], " z =", round(t6["people"], 4))
for name, best in [("Euclidean", S6.nsmallest(2, "euclidean")),
                   ("Cosine", S6.nlargest(2, "cosine"))]:
    print(f"\nImputed, top 2 {name}:\n", best.round(5))
    print(train.loc[best.index, ALL_INPUTS])

# ---------------------------------------------------------------- 6. Figures
# Figure 1: z-profile of the target against the two matches of each method.
# A line profile shows at once whether days share level (values) or shape (pattern).
fig, axes = plt.subplots(2, 1, figsize=(7.5, 7), sharey=True)
for ax, best, title in zip(axes, [top_e, top_c], ["Euclidean matches", "Cosine matches"]):
    ax.plot(FEATURES, t.values, "k-o", lw=2.5, label=f"{TARGET} (target)")
    for day, style in zip(best.index, ["--s", ":^"]):
        ax.plot(FEATURES, Z.loc[day].values, style, label=day)
    ax.axhline(0, color="gray", lw=0.8)              # 0 = training mean
    ax.set(title=title, ylabel="z-score (training)")
    ax.legend()
plt.tight_layout()
OUT = ROOT / "Question-1" / "Figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.savefig(OUT / "fig1_profiles.png", dpi=200)
plt.close()

# Figure 2: every training day placed by both scores (upper-left = good on both)
plt.figure(figsize=(7.5, 5))
plt.scatter(S.euclidean, S.cosine, s=10, color="lightgray", label="training days")
for best, marker, label in [(top_e, "s", "top 2 Euclidean"), (top_c, "^", "top 2 Cosine")]:
    plt.scatter(best.euclidean, best.cosine, s=80, marker=marker, label=label)
    for day, r in best.iterrows():
        plt.annotate(day, (r.euclidean, r.cosine), fontsize=9)
plt.xlabel("Euclidean distance (smaller is better)")
plt.ylabel("Cosine similarity (larger is better)")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "fig2_scores.png", dpi=200)
plt.close()

# Full details of the four selected days (rides/level shown only for discussion)
print("\n", train.loc[list(top_e.index) + list(top_c.index), ALL_INPUTS + ["rides", "level"]])
print(S.loc[list(top_e.index) + list(top_c.index)])
