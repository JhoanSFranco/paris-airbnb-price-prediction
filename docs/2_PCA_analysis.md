# Redundancy analysis of the 28 chosen features

Notebook: `notebooks/scratch/02_PCA_analisys.ipynb`

## Goal

The RF elimination chose 28 features (24 numeric + 4 categorical). Some of them may repeat the
same information. That does not hurt the Random Forest, but it makes the Linear Regression
coefficients unstable and hard to explain.

Goal: find the numeric variables that are **redundant** and remove them, keeping the
**original variables** (PCA is used to look at the data, not as an input to the model).

## Method

All steps are fitted on **train only** (hash split of `id`, same as the models).

1. **Standardize** the 24 numeric variables with `build_preprocessing` (same stages as the LR model).
   Check: mean = 0, std = 1.
2. **Correlation matrix** (Pearson). A pair is redundant if |corr| > **0.8**. We first planned 0.9;
   with 0.9 only the availability group and the host counts would be caught, and the pairs at 0.81–0.87
   (minimum nights, review scores) would stay, although they still make the LR coefficients unstable.
   0.8 is a common threshold for strong collinearity.
3. **PCA** on the standardized variables: explained variance and loadings.
4. **Decision:** in each redundant group, keep the variable with the highest RF importance.

Categorical variables (`room_type`, `property_type`, `neighbourhood_cleansed`, `license_type`)
are not part of this analysis.

## Results

### Correlated pairs (|corr| > 0.70, rule at 0.8)

| Pair | Correlation |
|---|---|
| `availability_90` – `availability_eoy` | 0.99 |
| `calculated_host_listings_count` – `calculated_host_listings_count_entire_homes` | 0.98 |
| `availability_60` – `availability_90` | 0.96 |
| `availability_60` – `availability_eoy` | 0.95 |
| `availability_30` – `availability_60` | 0.90 |
| `minimum_minimum_nights` – `minimum_nights_avg_ntm` | 0.87 |
| `review_scores_rating` – `review_scores_accuracy` | 0.87 |
| `maximum_minimum_nights` – `minimum_nights_avg_ntm` | 0.81 |
| `availability_30` – `availability_90` | 0.81 |
| `accommodates` – `beds` | 0.81 |
| `availability_30` – `availability_eoy` | 0.79 |
| `review_scores_rating` – `review_scores_cleanliness` | 0.78 |
| `review_scores_accuracy` – `review_scores_cleanliness` | 0.73 |

![Correlation matrix of the 24 numeric features](../outputs/figures/correlation_matrix_28.png)

### PCA

**15 of 24 components keep 95% of the variance**, so there are about 9 redundant dimensions.
The first five components match one group each:

| Component | Variance | Meaning |
|---|---|---|
| PC1 | 17.8% | Calendar availability: the 4 `availability_*` with equal weights |
| PC2 | 13.0% | Size: `accommodates`, `beds`, `bedrooms`, `bathrooms` |
| PC3 | 12.9% | Review scores |
| PC4 | 11.9% | Minimum nights |
| PC5 | 9.1% | Host size (listing counts) |

![Explained variance](../outputs/figures/pca_explained_variance.png)

![Loadings of the first 15 components](../outputs/figures/pca_loadings.png)

Not redundant:
- **Location** (`latitude`, `longitude`, `dist_center_km`, `review_scores_location`) is spread over
  PC6, PC7, PC11 and PC15.
- `n_amenities`, `minimum_nights`, `bathrooms`, `availability_365` and `host_listings_count`
  each dominate their own component, so no other variable repeats their information.

## Decision

| Group | Evidence | Keep | Remove |
|---|---|---|---|
| Availability | all 6 pairs 0.79–0.99; PC1 | `availability_30` | `availability_60`, `availability_90`, `availability_eoy` |
| Host | 0.98 | `calculated_host_listings_count` | `calculated_host_listings_count_entire_homes` |
| Minimum nights | chain: the average correlates with min (0.87) and max (0.81); min–max < 0.70 | `minimum_minimum_nights`, `maximum_minimum_nights` | `minimum_nights_avg_ntm` |
| Reviews | `rating`–`accuracy` 0.87; `cleanliness` < 0.8 | `review_scores_rating`, `review_scores_cleanliness` | `review_scores_accuracy` |
| Size | `accommodates`–`beds` 0.81 (borderline) | all | — `beds` is borderline: tested with and without it on validation. |


According to:

![RF feature importances](../outputs/figures/features_importance_rf.png)

In every group, the removed variable is also the one with the **lowest RF importance**
(round 1 of the RF elimination). Three methods agree: correlation, PCA and RF importance.

**Candidate cut: 28 → 22 features** (21 if `beds` is also removed). Checked on validation below.

## Limits

- PCA and correlation **ignore the price**. They show that a variable is redundant, not that it is useless.
- Correlated variables share their RF importance, so each one looks weaker than the group really is.
- The 0.8 threshold and the 95% variance rule are conventions, not laws. The removal is therefore
  checked on the price: the RF validation RMSE must stay within 1% of the best.

## Validation check: 28 vs 22 vs 21

Notebook: `notebooks/scratch/04_feature_set_validation.ipynb`. Results: `outputs/results/feature_set_validation.csv`.

Same split and RF settings as the elimination (fit = buckets 0–5, validation = 6–7, 3 seeds, 100 trees,
depth 10). The test set is not used. Rule, fixed before running: the smallest set whose RF validation
RMSE is within 1% of the best round of the elimination (0.3401 → limit 0.3435).

| Features | RF RMSE (log) | Above the best round | Within 1%? | RF MAE (€) | LR RMSE (log) | LR MAE (€) |
|---|---|---|---|---|---|---|
| 28 | 0.3424 | +0.7% | yes | 69.3 | 0.3665 | 75.1 |
| 22 | 0.3440 | +1.1% | no | 69.5 | 0.3674 | 75.2 |
| 21 (no `beds`) | 0.3439 | +1.1% | no | 69.5 | 0.3672 | 75.1 |

- The RF with 28 reproduces the elimination curve (0.3424 vs 0.3426): the method is consistent.
- Removing the 6 redundant columns costs little (≈ 0.2 € of MAE) but is just outside the 1% rule.
- The LR does not improve with fewer columns: the regularization (`regParam`) already handles the
  collinearity. The cut would only make the LR coefficients easier to read.
- `beds` makes no difference (22 ≈ 21).

## Decision (agreed with both of us)

**The final list is the 28 features** (`FINAL_FEATURES = FEATURES_28` in `src/final_candidate_columns.py`),
for both models:

- it follows the rule fixed before running, with no exception;
- one list for both models, so the LR vs RF comparison uses the same inputs;
- "what drives the price" is explained with the RF importances, not the LR coefficients,
  because correlated columns (e.g. the four `availability_*`) share their coefficients.

This analysis stays as the redundancy check: the 6 redundant columns were identified and tested,
and removing them did not pay off.

The 6 redundant columns (kept): `availability_60`, `availability_90`, `availability_eoy`,
`calculated_host_listings_count_entire_homes`, `minimum_nights_avg_ntm`, `review_scores_accuracy`.
The final list is in `docs/1_randomForest_analysis.md` (FINAL LIST section).
