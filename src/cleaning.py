"""Cleaning: raw Inside Airbnb listings -> numbers and simple categories.

- clean_candidates(raw): the 52 candidate features, translated only (no feature selection).
- clean(raw): the same, keeping only the 16 features of docs/data_contract.md.

Important: nothing here is "learned" from the data (no medians, no top-N computed
on the data). Missing values stay null and are imputed later by an Imputer inside the
Pipeline, fit on the training set only. This avoids data leakage.

Usage from a notebook in notebooks/:
    import sys; sys.path.append("..")
    from src.cleaning import clean_candidates, clean
    df_candidates = clean_candidates(raw)
    df_clean = clean(raw)
"""
from pyspark.sql import DataFrame, functions as F

# Provisional price limits (euros per night). To confirm with the EDA histogram.
PRICE_MIN = 15.0
PRICE_MAX = 1000.0

# minimum_nights above this value is capped (about 10% of listings are above 30).
MIN_NIGHTS_CAP = 30

# Fixed list: the 10 most frequent property types in the Sept 2026 snapshot (~98% of rows).
# Hard-coded on purpose (not computed from the data), so cleaning learns nothing.
TOP_PROPERTY_TYPES = [
    "Entire rental unit",
    "Private room in rental unit",
    "Entire condo",
    "Room in hotel",
    "Entire loft",
    "Private room in bed and breakfast",
    "Room in boutique hotel",
    "Entire home",
    "Private room in condo",
    "Entire serviced apartment",
]

# Center of Paris (Notre-Dame area), used for the distance feature.
PARIS_CENTER_LAT = 48.8566
PARIS_CENTER_LON = 2.3522

# Last day of the scrape (2026-09-18 to 2026-09-22), also the latest review date.
# Review dates are turned into "days before this date".
SCRAPE_DATE = "2026-09-22"

# Final columns, in the order of the data contract.
CONTRACT_COLUMNS = [
    "id", "price", "label",
    "accommodates", "bedrooms", "beds", "bathrooms",
    "room_type", "property_type", "neighbourhood_cleansed",
    "latitude", "longitude", "dist_center_km",
    "review_scores_rating", "number_of_reviews", "host_is_superhost",
    "minimum_nights", "availability_365", "n_amenities",
]


def _parse_price(col):
    """'$1,386.50' -> 1386.5"""
    return F.regexp_replace(col, r"[$,€\s]", "").cast("double")


def _parse_bathrooms(col):
    """'1.5 shared baths' -> 1.5, 'Half-bath' -> 0.5, 'No bathroom' -> 0.0"""
    number = F.regexp_extract(col, r"([0-9]+(\.[0-9]+)?)", 1)
    return (F.when(F.lower(col).contains("half-bath"), 0.5)
             .when(F.lower(col).contains("no bathroom"), 0.0)
             .when(number != "", number.cast("double"))
             .otherwise(None))


def _t_f_to_int(col):
    """'t' -> 1, 'f' -> 0, anything else -> null"""
    return F.when(col == "t", 1).when(col == "f", 0).otherwise(None)


def _haversine_km(lat, lon):
    """Great-circle distance (km) from (lat, lon) to the center of Paris."""
    lat1, lon1 = F.radians(lat), F.radians(lon)
    lat2, lon2 = F.radians(F.lit(PARIS_CENTER_LAT)), F.radians(F.lit(PARIS_CENTER_LON))
    a = (F.sin((lat2 - lat1) / 2) ** 2
         + F.cos(lat1) * F.cos(lat2) * F.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * F.asin(F.sqrt(a))


def _count_amenities(col):
    """'["Wifi", "Kitchen"]' -> 2. Null or unparsable -> null."""
    items = F.from_json(col, "array<string>")
    return F.when(items.isNull(), None).otherwise(F.size(items))


def _days_before_scrape(col):
    """'2026-09-12' -> 10 (days before SCRAPE_DATE). Null stays null."""
    return F.datediff(F.lit(SCRAPE_DATE).cast("date"), F.to_date(col))


def _license_type(col):
    """Registration number / mobility lease / hotel exempt / missing."""
    return (F.when(col.rlike("^[0-9]"), "number")  # also catches typos like '751150700614l'
             .when(F.lower(col).contains("mobilit"), "mobility lease")
             .when(F.lower(col).contains("hotel"), "hotel exempt")
             .otherwise("missing"))  # null, and 1 row 'aucun - non requis'


def _host_location_group(col):
    """'Paris, France' -> Paris, 'Lyon, France' -> rest of France, else abroad / missing."""
    return (F.when(col.isNull(), "missing")
             .when(F.lower(col).startswith("paris"), "Paris")
             .when(F.lower(col).contains("france"), "rest of France")
             .otherwise("abroad"))


def _keep_priced_rows(raw: DataFrame) -> DataFrame:
    """Row rules: cast id, parse the price, keep rows with a price between PRICE_MIN and PRICE_MAX, add label = log(price)."""
    return (raw
            .withColumn("id", F.col("id").cast("long"))
            .withColumn("price", _parse_price(F.col("price")))
            # The target is required: rows without a price cannot be used for training.
            .filter(F.col("price").isNotNull())
            .filter(F.col("price").between(PRICE_MIN, PRICE_MAX))
            .withColumn("label", F.log(F.col("price"))))


# ---------------------------------------------------------------------------
# Candidate cleaning: the 52 candidate columns kept by the Stage 1 cut.
# It only TRANSLATES columns (text -> numbers / simple categories) and chooses no feature.
# The choice is made later by the RF elimination (src/feature_selection.py).
# ---------------------------------------------------------------------------

# Whole numbers: counts, nights, days of availability.
CANDIDATE_INT_COLUMNS = [
    "accommodates",
    "minimum_nights", "maximum_nights",
    "minimum_minimum_nights", "maximum_minimum_nights",
    "minimum_maximum_nights", "maximum_maximum_nights",
    "availability_30", "availability_60", "availability_90", "availability_365", "availability_eoy",
    "number_of_reviews", "number_of_reviews_ltm", "number_of_reviews_l30d", "number_of_reviews_ly",
    "host_listings_count", "calculated_host_listings_count",
    "calculated_host_listings_count_entire_homes",
    "calculated_host_listings_count_private_rooms",
    "calculated_host_listings_count_shared_rooms",
]

# Decimal numbers. The review scores are null when the listing has no review yet.
CANDIDATE_DOUBLE_COLUMNS = [
    "bedrooms", "beds", "latitude", "longitude",
    "minimum_nights_avg_ntm", "maximum_nights_avg_ntm",
    "reviews_per_month",
    "review_scores_rating", "review_scores_accuracy", "review_scores_cleanliness",
    "review_scores_checkin", "review_scores_communication", "review_scores_location",
    "review_scores_value",
]

# "t" / "f" flags -> 1 / 0.
CANDIDATE_T_F_COLUMNS = [
    "host_is_superhost", "host_has_profile_pic", "host_identity_verified", "has_availability",
]

# Few distinct values: strings, indexed later by StringIndexer.
CANDIDATE_CATEGORICAL_COLUMNS = [
    "room_type", "property_type", "neighbourhood_cleansed",
    "license_type",         # from license (4 values)
    "host_location_group",  # from host_location (4 values)
]

# Numeric columns built by clean_candidates() from other columns.
CANDIDATE_DERIVED_COLUMNS = [
    "bathrooms",          # from bathrooms_text
    "n_amenities",        # from amenities
    "dist_center_km",     # from latitude, longitude
    "host_years_as_user", # from hosts_time_as_user_years + _months
    "host_years_as_host", # from hosts_time_as_host_years + _months
    "has_reviews",        # 1 if number_of_reviews > 0
    "first_review_days",  # from first_review (null if no review)
    "last_review_days",   # from last_review (null if no review)
]

# What the RF / build_preprocessing() receive.
CANDIDATE_NUMERIC_COLUMNS = (CANDIDATE_INT_COLUMNS + CANDIDATE_DOUBLE_COLUMNS
                             + CANDIDATE_T_F_COLUMNS + CANDIDATE_DERIVED_COLUMNS)


def clean_candidates(raw: DataFrame) -> DataFrame:
    """Translate the 52 candidate columns of a raw DataFrame read as strings.

    Same rows as clean(). Returns id, price, label, then every candidate column:
    numeric ones as int/double (CANDIDATE_NUMERIC_COLUMNS),
    categorical ones as strings (CANDIDATE_CATEGORICAL_COLUMNS).
    """
    df = _keep_priced_rows(raw)

    # Plain casts: all these columns hold clean numbers (checked on the sample).
    df = df.withColumns({c: F.col(c).cast("int") for c in CANDIDATE_INT_COLUMNS})
    df = df.withColumns({c: F.col(c).cast("double") for c in CANDIDATE_DOUBLE_COLUMNS})
    df = df.withColumns({c: _t_f_to_int(F.col(c)) for c in CANDIDATE_T_F_COLUMNS})

    df = (df
          # Cap long stays. (F.least would turn null into the cap, so use when instead.)
          .withColumn("minimum_nights",
                      F.when(F.col("minimum_nights") > MIN_NIGHTS_CAP, MIN_NIGHTS_CAP)
                       .otherwise(F.col("minimum_nights")))
          .withColumn("property_type",
                      F.when(F.col("property_type").isin(TOP_PROPERTY_TYPES), F.col("property_type"))
                       .otherwise("Other"))

          # Derived columns
          .withColumn("bathrooms", _parse_bathrooms(F.col("bathrooms_text")))
          .withColumn("n_amenities", _count_amenities(F.col("amenities")))
          .withColumn("dist_center_km", _haversine_km(F.col("latitude"), F.col("longitude")))
          # The months are what is left after the years (0 to 11): 7 years + 6 months -> 7.5
          .withColumn("host_years_as_user",
                      F.col("hosts_time_as_user_years").cast("int")
                      + F.col("hosts_time_as_user_months").cast("int") / 12)
          .withColumn("host_years_as_host",
                      F.col("hosts_time_as_host_years").cast("int")
                      + F.col("hosts_time_as_host_months").cast("int") / 12)
          # Review scores are null exactly when number_of_reviews = 0 (checked on the sample).
          # The Imputer fills these nulls with a median; this flag tells the model they were empty.
          .withColumn("has_reviews", (F.col("number_of_reviews") > 0).cast("int"))
          .withColumn("first_review_days", _days_before_scrape(F.col("first_review")))
          .withColumn("last_review_days", _days_before_scrape(F.col("last_review")))
          # Too many distinct values for the RF (maxBins): grouped into 4 categories each.
          .withColumn("license_type", _license_type(F.col("license")))
          .withColumn("host_location_group", _host_location_group(F.col("host_location")))
          )

    columns = ["id", "price", "label"] + CANDIDATE_NUMERIC_COLUMNS + CANDIDATE_CATEGORICAL_COLUMNS
    return df.select(columns)


def clean(raw: DataFrame) -> DataFrame:
    """The 16 "domain hypothesis" features of docs/data_contract.md.

    Same conversions as clean_candidates(), keeping only CONTRACT_COLUMNS.
    Kept for comparison with FINAL_FEATURES (the 28 chosen by the RF elimination).
    """
    return clean_candidates(raw).select(CONTRACT_COLUMNS)
