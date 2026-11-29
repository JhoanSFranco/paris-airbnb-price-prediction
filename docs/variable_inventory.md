# Variable inventory: Stage 1 (rule-based cut)

Source: `notebooks/scratch/00_step0_explore.ipynb`, run on the full `listings.csv`
(77,149 rows, 90 columns; 43,537 rows have a price).

Result: 90 columns -> 54 kept (`price` + `id` + 52 candidate features), 36 dropped.
Each dropped column has one reason below. A column that fits two reasons is listed once.

Null % = share of rows that are null, empty or the text "NULL", measured on all 77,149 rows.

## Dropped columns (36)

### 1. Empty: 100% null (13)

No value in any row, so they carry no information.

| Column | Null % |
|---|---|
| host_since | 100 |
| host_response_time | 100 |
| host_response_rate | 100 |
| host_acceptance_rate | 100 |
| host_thumbnail_url | 100 |
| host_neighbourhood | 100 |
| host_total_listings_count | 100 |
| neighborhood_overview | 100 |
| neighbourhood | 100 |
| neighbourhood_group_cleansed | 100 |
| bathrooms | 100 (the information is in `bathrooms_text`, which is kept) |
| calendar_updated | 100 |
| instant_bookable | 100 |

### 2. URLs and photos (5)

Links to web pages or images. They identify a page, they don't describe the listing.

| Column |
|---|
| listing_url |
| picture_url |
| host_url |
| host_profile_url |
| host_picture_url |

### 3. System IDs (3)

Technical identifiers with no meaning for the price.
`id` is kept, but only as an identifier: the train/test split is a hash of it. It is never a feature.

| Column |
|---|
| scrape_id |
| host_id |
| host_profile_id |

### 4. Scrape metadata and personal names (4)

They describe when and how the data was collected, or who the host is, not the listing.

| Column |
|---|
| last_scraped |
| source |
| calendar_last_scraped |
| host_name |

### 5. Free text (3)

Would need text processing (NLP), which is out of the project scope.

| Column |
|---|
| name |
| description |
| host_about |

### 6. Constant (1)

Same value ("None") in every row, so it can't explain any difference in price.

| Column |
|---|
| host_verifications |

### 7. Target leakage (6)

Computed from the price itself. Keeping them would let the model "see" the answer.

| Column | Why it leaks |
|---|---|
| price_quote_checkin_date | part of a price quote |
| price_quote_checkout_date | part of a price quote |
| price_quote_total_price | the price for the quoted stay |
| price_quote_price_per_night | the nightly price itself |
| price_quote_raw | the full quote, price included |
| estimated_revenue_l365d | = estimated_occupancy_l365d x price on every row (largest gap 0.50 €, rounding) |

### 8. Outcome, not a characteristic (1)

| Column | Why |
|---|---|
| estimated_occupancy_l365d | A result of the demand (and of the price), not a property of the listing. Correlation with log(price) is -0.08, so little is lost by removing it. |

## Kept columns (54)

`price` (target, becomes `label` = log(price)), `id` (identifier, for the split only), and 52 candidate
features. These are only candidates: the final choice comes from Stage 2 (RF elimination +
correlation per group).

| Group | Columns |
|---|---|
| Host (13) | hosts_time_as_user_years, hosts_time_as_user_months, hosts_time_as_host_years, hosts_time_as_host_months, host_location, host_is_superhost, host_listings_count, host_has_profile_pic, host_identity_verified, calculated_host_listings_count, calculated_host_listings_count_entire_homes, calculated_host_listings_count_private_rooms, calculated_host_listings_count_shared_rooms |
| License (1) | license |
| Location (3) | neighbourhood_cleansed, latitude, longitude |
| Type and size (7) | property_type, room_type, accommodates, bathrooms_text, bedrooms, beds, amenities |
| Night limits (8) | minimum_nights, maximum_nights, minimum_minimum_nights, maximum_minimum_nights, minimum_maximum_nights, maximum_maximum_nights, minimum_nights_avg_ntm, maximum_nights_avg_ntm |
| Availability (6) | has_availability, availability_30, availability_60, availability_90, availability_365, availability_eoy |
| Reviews (14) | number_of_reviews, number_of_reviews_ltm, number_of_reviews_l30d, number_of_reviews_ly, reviews_per_month, first_review, last_review, review_scores_rating, review_scores_accuracy, review_scores_cleanliness, review_scores_checkin, review_scores_communication, review_scores_location, review_scores_value |

Some kept columns have nulls, which is not a reason to drop them:
- review scores, `first_review`, `last_review`, `reviews_per_month`: 20.0% null = listings with no reviews yet
- `license`: 20.5% null = no license number
- `host_location`: 21.4% null = the host didn't fill it in

How each kept column is converted (text -> number, t/f -> 1/0, ...) is in `src/raw_columns.py`
and `src/cleaning_for_53_rows.py`. Conversion keeps every column; it removes none.

## Stage 2 (to fill after the RF elimination)

For each candidate: kept / removed in the final set, and the evidence (RF round where it was
removed, correlation with another column of its group).
