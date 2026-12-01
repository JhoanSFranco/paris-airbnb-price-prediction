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

**Result: 28 → 22 features** (21 if `beds` is also removed).

## Limits

- PCA and correlation **ignore the price**. They show that a variable is redundant, not that it is useless.
- Correlated variables share their RF importance, so each one looks weaker than the group really is.
- The 0.8 threshold and the 95% variance rule are conventions, not laws. The removal is therefore
  checked on the price: the RF validation RMSE must stay within 1% of the best (next step).

## Next step

Compare 28 vs 22 vs 21 (without `beds`) on **validation** (fit = buckets 0–5, validation = 6–7),
never on the test set: `notebooks/scratch/04_feature_set_validation.ipynb`.
Rule, same as the elimination: the smallest set whose RF validation RMSE is within 1% of the best.
If the error barely changes, the removal is justified: a simpler model with the same accuracy.


## FINAL LIST OF THIS ANALYSIS

**22 features** = the 28 chosen by the RF elimination − 6 redundant.

| Type | Features |
|---|---|
| Size | `accommodates`, `bedrooms`, `beds`*, `bathrooms` |
| Location | `latitude`, `longitude`, `dist_center_km`, `neighbourhood_cleansed`, `review_scores_location` |
| Stay rules | `minimum_nights`, `minimum_minimum_nights`, `maximum_minimum_nights` |
| Availability | `availability_30`, `availability_365` |
| Host | `host_listings_count`, `calculated_host_listings_count` |
| Reviews | `review_scores_rating`, `review_scores_cleanliness` |
| Listing | `room_type`, `property_type`, `license_type`, `n_amenities` |

\* `beds` is borderline (corr 0.81 with `accommodates`): kept here, tested without it (`lr_21`).

**Removed (6):** `availability_60`, `availability_90`, `availability_eoy`,
`calculated_host_listings_count_entire_homes`, `minimum_nights_avg_ntm`, `review_scores_accuracy`.

Ready to paste in a notebook (18 numeric + 4 categorical):

```python
FEATURES_22 = [
    # numeric
    "accommodates", "bedrooms", "beds", "bathrooms",
    "latitude", "longitude", "dist_center_km", "review_scores_location",
    "minimum_nights", "minimum_minimum_nights", "maximum_minimum_nights",
    "availability_30", "availability_365",
    "host_listings_count", "calculated_host_listings_count",
    "review_scores_rating", "review_scores_cleanliness",
    "n_amenities",
    # categorical
    "room_type", "property_type", "neighbourhood_cleansed", "license_type",
]
FEATURES_21 = [f for f in FEATURES_22 if f != "beds"]
```