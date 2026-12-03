"""Data processing: clean DataFrame -> one 'features' vector column.

Knows nothing about where the data comes from (e.g. clean_candidates()).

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
    one_hot:  True for Linear Regression. False for Random Forest (trees split on the index directly).
    scale:    True for Linear Regression (standardize the final vector). False for Random Forest
              (trees only compare values, so the scale does not matter).

    One-hot encoding: each category becomes its own 0/1 slot.
        room_type index 1 ("Private room") -> [0, 1, 0, 0]
        Without it, the LR would read index 3 as "three times" index 1.

    Standardizing: each slot becomes (value - mean) / std, with mean and std learned on train.
        e.g. if accommodates has mean 3.2 and std 1.6: 2 guests -> -0.75, 6 guests -> +1.75
        After scaling, every slot has mean 0 and std 1, so a value says how many standard
        deviations it is above (+) or below (-) the average. This lets the Ridge penalty treat
        all coefficients equally, whatever the unit of the feature (guests, km, days...).
    """
    stages = []

    # 1. Imputer (Estimator): learns the median of each numeric column on train,
    #    then fills the nulls with it. Example: beds = null -> 1.
    num_imp = [f"{c}_imp" for c in num_cols]
    stages.append(Imputer(inputCols=num_cols, outputCols=num_imp, strategy="median"))

    # 2. StringIndexer (Estimator): learns the categories on train and maps each one to a number
    #    (0 = most frequent). handleInvalid="keep": a null or a category never seen in train
    #    gets its own extra index instead of crashing.
    cat_idx = [f"{c}_idx" for c in cat_cols]
    stages.append(StringIndexer(inputCols=cat_cols, outputCols=cat_idx, handleInvalid="keep"))

    # 3. OneHotEncoder (Estimator, LR only): index -> 0/1 vector.
    if one_hot:
        cat_out = [f"{c}_ohe" for c in cat_cols]
        stages.append(OneHotEncoder(inputCols=cat_idx, outputCols=cat_out, handleInvalid="keep"))
    else:
        cat_out = cat_idx

    # 4. VectorAssembler (Transformer, learns nothing): all feature columns -> one vector,
    #    the single input column that MLlib models read.
    assembled = "features_raw" if scale else FEATURES_COL
    stages.append(VectorAssembler(inputCols=num_imp + cat_out, outputCol=assembled))

    # 5. StandardScaler (Estimator, LR only): learns mean and std of each slot on train.
    if scale:
        stages.append(StandardScaler(inputCol=assembled, outputCol=FEATURES_COL,
                                     withMean=True, withStd=True))

    return stages
