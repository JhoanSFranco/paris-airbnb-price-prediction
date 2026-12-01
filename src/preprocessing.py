"""Data processing: clean DataFrame -> one 'features' vector column.

Knows nothing about where the data comes from for example clean().

Returns UNFITTED stages (the recipe). The caller fits them on the TRAIN set only:
    stages = build_preprocessing(num_cols, cat_cols)
    model = Pipeline(stages=stages + [LinearRegression()]).fit(train)
Everything learned (medians, category lists, means) then comes from train: no leakage.
"""
from pyspark.ml.feature import (Imputer, OneHotEncoder, StandardScaler,
                                StringIndexer, VectorAssembler)

FEATURES_COL = "features"


def build_preprocessing(num_cols, cat_cols, one_hot=True, scale=True):
    """Stages that turn num_cols + cat_cols into the FEATURES_COL vector.

    num_cols: numeric columns (int or double), nulls allowed.
    cat_cols: string columns, nulls allowed.
    one_hot:  True for Linear Regression. False for Random Forest (trees read the index).
    scale:    True to standardize the final vector (mean 0, std 1).

    Means for one_hot: 
        One hot means that each category is going to represent his own 0/1 column
        For example:
            Is like have a table each column is a category and each row is a listing,
            if the listing has that category then 1 else 0.

    This is necessary for the LR model         

    Means of standardize:
        For example, each number it says how far away is from his typical value:
        In the scales
        For mean,
            If mean = 0, the the value is average
            More than average  -> positive
            Less than average  -> negative

        For std,
            If std = 1, the value is typical
            If std < 1, the value is less than typical
            If std > 1, the value is more than typical
            For example if std = 3 "Very far above from the average"


    """
    stages = []

    #  In numerical variables fill null with the median of each column
    #  That is call (learned on train).
    num_imp = [f"{c}_imp" for c in num_cols]
    stages.append(Imputer(inputCols=num_cols, outputCols=num_imp, strategy="median"))

    #   Categorical: text -> index (0 = most frequent category, learned on train).
    #       handleInvalid="keep": a null or a category never seen in train gets its own
    #       extra index instead of crashing.
    cat_idx = [f"{c}_idx" for c in cat_cols]
    stages.append(StringIndexer(inputCols=cat_cols, outputCols=cat_idx, handleInvalid="keep"))

    #   Categorical: index -> 0/1 vector
    #   So LR doesn't read index 7 as "bigger" than 3.
    if one_hot:
        cat_out = [f"{c}_ohe" for c in cat_cols]
        stages.append(OneHotEncoder(inputCols=cat_idx, outputCols=cat_out, handleInvalid="keep"))
    else:
        cat_out = cat_idx

    # 4. All features -> one vector (VectorAssembler). 
    assembled = "features_raw" if scale else FEATURES_COL
    stages.append(VectorAssembler(inputCols=num_imp + cat_out, outputCol=assembled))

    # 5. Same scale for every feature (mean 0, std 1).
    if scale:
        stages.append(StandardScaler(inputCol=assembled, outputCol=FEATURES_COL,
                                     withMean=True, withStd=True))

    return stages
