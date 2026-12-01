"""Feature lists for the final models.

FEATURES_28: chosen by the iterative RF elimination (docs/1_randomForest_analysis.md).
FEATURES_22: FEATURES_28 minus 6 redundant columns (|corr| > 0.8, docs/2_PCA_analysis.md).
FEATURES_21: FEATURES_22 without `beds` (borderline: corr 0.81 with `accommodates`).
The choice between them was made on validation (notebooks/scratch/04_feature_set_validation.ipynb):
22 and 21 are +1.1% above the best RF RMSE (rule: within 1%), so FINAL_FEATURES = FEATURES_28.
"""

FEATURES_CATEGORICAL = [
    "room_type", "property_type", "neighbourhood_cleansed", "license_type",
]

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

# The 6 redundant columns removed from FEATURES_28 (one per correlated group, the one with
# the lowest RF importance).
REDUNDANT = [
    "availability_60", "availability_90", "availability_eoy",
    "calculated_host_listings_count_entire_homes",
    "minimum_nights_avg_ntm",
    "review_scores_accuracy",
]

FEATURES_22 = [f for f in FEATURES_28 if f not in REDUNDANT]
FEATURES_21 = [f for f in FEATURES_22 if f != "beds"]

# The list used by both final models (LR and RF).
FINAL_FEATURES = FEATURES_28
