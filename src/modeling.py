# Modeling: split, baseline, pipeline (preprocessing + model), evaluation.

# No feature list is imported here: the caller passes num_cols and cat_cols, so the same
# code runs on the current 16, the 53 candidates, or FINAL_FEATURES.

# Expected input (output of the cleaning step): id (long), price (euros), label (log price)
# + the feature columns.

# Run from the project root:  python -m src.modeling [path/to/listings.csv]
# 

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql import DataFrame, functions as F

from src.preprocessing import FEATURES_COL, build_preprocessing

# Split rule 80% train / 20%  test
# For example if we want 70% train / 30% test, we can change N_BUCKETS = 10 and TEST_FROM_BUCKET = 7
N_BUCKETS = 10 
TEST_FROM_BUCKET = 8 


def split(df: DataFrame):
    """Train (80%) / test (20%) by a hash of the listing id.

    Not randomSplit(seed=42): it draws per partition, in row order, so the result changes
    when the data is partitioned differently (after a repartition only 172 of 925 test rows
    stayed the same). The hash depends only on each row's own id, so every model, on any
    machine, is tested on exactly the same rows.
    """
    assert dict(df.dtypes)["id"] == "bigint", "id must be a long: hash(12345) != hash('12345')"

    # add a bucket column and put a hash of the id for each column,
    #   and then take the mod of the hash to get a number between 0 and N_BUCKETS-1
    bucketed = df.withColumn("bucket", F.abs(F.hash("id")) % N_BUCKETS)

    # the TRAIN set is all rows with bucket < TEST_FROM_BUCKET, the test set is the rest
    train = bucketed.filter(F.col("bucket") < TEST_FROM_BUCKET).drop("bucket")

    # the TEST set is all rows with bucket >= TEST_FROM_BUCKET, the test set is the rest
    test = bucketed.filter(F.col("bucket") >= TEST_FROM_BUCKET).drop("bucket")
    return train, test


def evaluate(predictions: DataFrame) -> dict:
    """Metrics for any model. 
        Needs columns: 
            label, 
            prediction (log price),
            price (euros).

    Euros: the model predicts log(price), so exp(prediction) is the predicted price.
    Log: what the model actually optimizes.
    """
    pred = predictions.withColumn("price_pred", F.exp("prediction"))

    eur = RegressionEvaluator(labelCol="price", predictionCol="price_pred")
    log = RegressionEvaluator(labelCol="label", predictionCol="prediction")

    return {
        "rmse_eur": eur.evaluate(pred, {eur.metricName: "rmse"}),
        "mae_eur": eur.evaluate(pred, {eur.metricName: "mae"}),
        "r2_eur": eur.evaluate(pred, {eur.metricName: "r2"}),
        "rmse_log": log.evaluate(pred, {log.metricName: "rmse"}),
        "r2_log": log.evaluate(pred, {log.metricName: "r2"}),
    }


def baseline(train: DataFrame, test: DataFrame) -> DataFrame:
    """Predict the same value for every listing: the median of label on TRAIN.

    The median of log(price) is the log of the median price, so in euros this is
    "always predict the median price". Any real model must beat it.
    """
    median_label = train.approxQuantile("label", [0.5], 0.001)[0]
    return test.withColumn("prediction", F.lit(median_label))


def build_pipeline(num_cols, cat_cols, model, **prep_options) -> Pipeline:
    """Preprocessing stages + a model, as one unfitted Pipeline.

    prep_options go to build_preprocessing (one_hot, scale).
    """
    return Pipeline(stages=build_preprocessing(num_cols, cat_cols, **prep_options) + [model])


def describe(fitted_pipeline) -> None:
    """Print what each fitted stage learned (all of it learned on train)."""
    for stage in fitted_pipeline.stages:
        name = type(stage).__name__
        if name == "ImputerModel":
            print("\nImputer, medians learned on train:")
            for col, value in stage.surrogateDF.first().asDict().items():
                print(f"  {col:<30} {value}")
        elif name == "StringIndexerModel":
            print("\nStringIndexer, categories learned on train (index 0 = most frequent):")
            for col, labels in zip(stage.getInputCols(), stage.labelsArray):
                print(f"  {col:<30} {len(labels)} categories: {list(labels)[:5]} ...")
        elif name == "OneHotEncoderModel":
            print(f"\nOneHotEncoder, category sizes: {stage.categorySizes}")
        elif name == "VectorAssembler":
            print(f"VectorAssembler, {len(stage.getInputCols())} input columns -> one vector")
        elif name == "StandardScalerModel":
            print(f"\nStandardScaler, mean and std of {len(stage.mean)} vector slots learned on train")
        elif name == "LinearRegressionModel":
            print(f"\nLinearRegression: intercept {stage.intercept:.4f}, "
                  f"{stage.numFeatures} coefficients, R² on train {stage.summary.r2:.3f}")
        else:
            print(name)

