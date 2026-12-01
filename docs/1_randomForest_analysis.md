# Random Forest feature elimination: analysis

Notebook: `notebooks/scratch/02_rf_elimination_candidates.ipynb`
Outputs: `outputs/results/rfe_rounds.csv`, `outputs/figures/rfe_curve.png`

## Goal

Choose, from the **52 candidate features** produced by `clean_candidates()`
(47 numeric + 5 categorical), the smallest set that predicts the price as well as all of them.

## Method

**Data split** (hash of `id`, so every listing always lands in the same part):

| Part | Buckets | Share | Rows | Use |
|---|---|---|---|---|
| fit | 0–5 | 60% | 25,303 | the RF learns here |
| validation | 6–7 | 20% | 8,293 | the error is measured here |
| test | 8–9 | 20% | — | **never used** in the selection |

**Preprocessing:** median `Imputer` for numeric columns, `StringIndexer` for categorical ones
(no one-hot: each categorical column counts as one feature). Fitted on the fit part only.

**Model:** `RandomForestRegressor` on `label` = log(price), 100 trees, depth 10, `maxBins=64`.
Each round trains **3 forests (seeds 42, 43, 44)** and averages the importances and the error,
so a feature is not removed by bad luck.

**Elimination loop:**
1. Train, measure the validation RMSE, rank the features by importance.
2. Remove the least important: **3 per round while more than 20 are left, then 1 per round**.
3. Repeat until 2 features are left.

**Selection rule (fixed before running):** the smallest set whose validation RMSE is within
**1% of the best round**.

**Method check:** in `01_rf_elimination_test.ipynb` a column of pure random noise was added;
the method removed it in the 2nd round, as expected.

## Results

### Validation error by round

| Features | RMSE (log) | R² | Removed after this round |
|---|---|---|---|
| 52 | 0.3403 | 0.735 | `host_identity_verified`, `has_availability`, `host_has_profile_pic` |
| 49 | 0.3405 | 0.734 | `host_is_superhost`, `number_of_reviews_l30d`, `has_reviews` |
| 46 | 0.3406 | 0.734 | `maximum_maximum_nights`, `calculated_host_listings_count_shared_rooms`, `host_location_group` |
| **43** | **0.3401** | **0.735** | `review_scores_checkin`, `number_of_reviews_ly`, `maximum_nights` ← best |
| 40 | 0.3404 | 0.735 | `review_scores_communication`, `first_review_days`, `minimum_maximum_nights` |
| 37 | 0.3404 | 0.735 | `maximum_nights_avg_ntm`, `number_of_reviews`, `last_review_days` |
| 34 | 0.3407 | 0.734 | `reviews_per_month`, `calculated_host_listings_count_private_rooms`, `review_scores_value` |
| 31 | 0.3410 | 0.734 | `number_of_reviews_ltm`, `host_years_as_user`, `host_years_as_host` |
| **28** | **0.3426** | **0.731** | `review_scores_accuracy`, `availability_365`, `room_type` ← **chosen** |
| 25 | 0.3435 | 0.730 | `latitude`, `calculated_host_listings_count_entire_homes`, `host_listings_count` |
| 22 | 0.3441 | 0.729 | `review_scores_rating`, `review_scores_location`, `availability_eoy` |
| 19 | 0.3465 | 0.725 | `dist_center_km` |
| 16 | 0.3520 | 0.716 | `minimum_nights_avg_ntm` |
| 13 | 0.3517 | 0.717 | `review_scores_cleanliness` |
| 12 | 0.3604 | 0.703 | `n_amenities` |
| 8 | 0.3813 | 0.667 | `license_type` |
| 5 | 0.4166 | 0.602 | `neighbourhood_cleansed` |
| 4 | 0.4606 | 0.514 | `minimum_nights` |
| 2 | 0.4748 | 0.484 | — (`accommodates`, `minimum_minimum_nights` remain) |

(Some 1-feature rounds below 19 are omitted; the full table is in `rfe_rounds.csv`.)

### Reading the curve

- **52 → 31 features: flat.** The RMSE stays between 0.3401 and 0.3410. **21 features were removed
  without any loss**: host profile flags, review counts, detailed review sub-scores, host seniority,
  maximum-nights rules.
- **28 features: chosen.** Best RMSE 0.3401 → limit 0.3401 × 1.01 = 0.3435. With 28 the RMSE is 0.3426,
  inside the limit; with 25 it is just outside. 28 is the smallest set inside.
- **Below 19: the error rises steadily**, and it jumps when key features go:
  `n_amenities` (12 → 11: +0.009), `neighbourhood_cleansed` (5 → 4: +0.044),
  `minimum_nights` (4 → 3).
- **Noise level:** between rounds 15 and 13 the RMSE goes slightly *down* (0.3531 → 0.3517).
  Differences of about 0.001 are noise. The 1% tolerance (≈ 0.0034) is above that noise, so the
  rule does not choose a set by chance.

### The 28 chosen features

| Type | Features |
|---|---|
| Size | `accommodates`, `bedrooms`, `beds`, `bathrooms` |
| Location | `latitude`, `longitude`, `dist_center_km`, `neighbourhood_cleansed`, `review_scores_location` |
| Stay rules | `minimum_nights`, `minimum_minimum_nights`, `maximum_minimum_nights`, `minimum_nights_avg_ntm` |
| Availability | `availability_30`, `availability_60`, `availability_90`, `availability_365`, `availability_eoy` |
| Host | `host_listings_count`, `calculated_host_listings_count`, `calculated_host_listings_count_entire_homes` |
| Reviews | `review_scores_rating`, `review_scores_accuracy`, `review_scores_cleanliness` |
| Listing | `room_type`, `property_type`, `license_type`, `n_amenities` |

### What matters most

The last features to survive are the most useful for the RF:
`accommodates`, `minimum_minimum_nights`, `bedrooms`, `minimum_nights`, `neighbourhood_cleansed`,
`availability_30`, `bathrooms`, `license_type`, `property_type`.

- **Size** (`accommodates`, `bedrooms`, `bathrooms`) is the strongest signal of price.
- **Location** enters mainly through `neighbourhood_cleansed`; removing it costs the most (+0.044).
- **Stay rules** (minimum nights) rank surprisingly high. They probably separate types of rental
  (short tourist stays vs. longer stays), which have different prices. To confirm in the analysis.
- **Removed early:** host profile flags (`host_identity_verified`, `host_has_profile_pic`,
  `host_is_superhost`) and most review counts carry almost no information about price.

## Limits

- **The RF importance favours continuous variables** with many values; categorical columns with few
  categories (`room_type`) can look weaker than they are. `room_type` was removed right after the
  chosen round, probably because `property_type` already carries the same information.
- **Correlated features share their importance**, so the elimination does not remove redundancy:
  the 5 `availability_*` columns, for example, all survive in the 28. This is checked in
  `docs/2_PCA_analysis.md`: removing the 6 redundant columns did not pass the 1% rule on
  validation, so the 28 are kept.
- The features were chosen for a **Random Forest**. They are not necessarily the best set for the
  Linear Regression.
- The selection uses the validation part only; the final score must come from the **test** set.

## Next step

The redundancy check (`docs/2_PCA_analysis.md`) keeps the 28. Next: train the final RF and LR on the
full train set (80%) with these 28 features and compare them once on the test set.


## FINAL LIST (`FINAL_FEATURES`)

**28 features** = the smallest set within 1% of the best validation RMSE (0.3426 vs 0.3401).

| Type | Features |
|---|---|
| Size | `accommodates`, `bedrooms`, `beds`, `bathrooms` |
| Location | `latitude`, `longitude`, `dist_center_km`, `neighbourhood_cleansed`, `review_scores_location` |
| Stay rules | `minimum_nights`, `minimum_minimum_nights`, `maximum_minimum_nights`, `minimum_nights_avg_ntm` |
| Availability | `availability_30`, `availability_60`, `availability_90`, `availability_365`, `availability_eoy` |
| Host | `host_listings_count`, `calculated_host_listings_count`, `calculated_host_listings_count_entire_homes` |
| Reviews | `review_scores_rating`, `review_scores_accuracy`, `review_scores_cleanliness` |
| Listing | `room_type`, `property_type`, `license_type`, `n_amenities` |

**Removed (24)**, in elimination order (least useful first):
`host_identity_verified`, `has_availability`, `host_has_profile_pic`, `host_is_superhost`,
`number_of_reviews_l30d`, `has_reviews`, `maximum_maximum_nights`,
`calculated_host_listings_count_shared_rooms`, `host_location_group`, `review_scores_checkin`,
`number_of_reviews_ly`, `maximum_nights`, `review_scores_communication`, `first_review_days`,
`minimum_maximum_nights`, `maximum_nights_avg_ntm`, `number_of_reviews`, `last_review_days`,
`reviews_per_month`, `calculated_host_listings_count_private_rooms`, `review_scores_value`,
`number_of_reviews_ltm`, `host_years_as_user`, `host_years_as_host`.

Ready to paste in a notebook (24 numeric + 4 categorical):

```python
FEATURES_28 = [
    # numeric
    "accommodates", "bedrooms", "beds", "bathrooms",
    "latitude", "longitude", "dist_center_km", "review_scores_location",
    "minimum_nights", "minimum_minimum_nights", "maximum_minimum_nights", "minimum_nights_avg_ntm",
    "availability_30", "availability_60", "availability_90", "availability_365", "availability_eoy",
    "host_listings_count", "calculated_host_listings_count",
    "calculated_host_listings_count_entire_homes",
    "review_scores_rating", "review_scores_accuracy", "review_scores_cleanliness",
    "n_amenities",
    # categorical
    "room_type", "property_type", "neighbourhood_cleansed", "license_type",
]
```

In the code: `FINAL_FEATURES = FEATURES_28` in `src/final_candidate_columns.py`. The redundancy check in
`docs/2_PCA_analysis.md` confirmed this list (28 vs 22 vs 21 on validation).
