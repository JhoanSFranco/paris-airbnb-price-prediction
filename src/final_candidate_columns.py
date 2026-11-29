FEATURES_CATEGORICAL = [
    "room_type", "property_type", "neighbourhood_cleansed", "license_type",
]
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