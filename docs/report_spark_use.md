# How we use Spark: Airbnb Paris price prediction

**Authors:** Jhoan Sebastian Franco and Rafael Paz  
**Course:** UE IBDS, Big Data & Spark

## 1. Overview

We predict the nightly price of Airbnb listings in Paris with Apache Spark 4.2.0 (PySpark). It is a
regression on `label = log(price)`, comparing Linear Regression and Random Forest with a baseline that
always predicts the median price. The data is the Inside Airbnb `listings.csv` file (September 2026):
77,149 listings and 90 columns, of which 41,989 remain after cleaning.

Spark covers the whole chain, from reading the CSV to evaluating the models. pandas and Matplotlib are
used only to display small results.

The reusable code is in `src/`, and the notebooks import it, so they share the same cleaning, split and
evaluation.

| File | Role |
|---|---|
| `src/cleaning.py` | Raw text to numeric and categorical columns |
| `src/feature_selection.py` | Iterative Random Forest elimination |
| `src/final_candidate_columns.py` | The feature lists |
| `src/preprocessing.py` | The preprocessing stages |
| `src/modeling.py` | Split, baseline, pipeline, evaluation |
| `notebooks/airbnb_price_prediction.ipynb` | The final end-to-end notebook |
| `notebooks/scratch/` | Exploration, feature selection and model experiments |

## 2. Libraries

| Library | What we use it for | Where |
|---|---|---|
| `pyspark.sql` (`SparkSession`, `DataFrame`, `functions`) | Loading, cleaning, filtering, aggregation | `src/`, notebooks |
| `pyspark.ml.feature` | `Imputer`, `StringIndexer`, `OneHotEncoder`, `VectorAssembler`, `StandardScaler`; also `Bucketizer`, `PCA`, `VectorSlicer` | `preprocessing.py`, `feature_selection.py`, notebooks |
| `pyspark.ml.regression` | `LinearRegression`, `RandomForestRegressor` | `feature_selection.py`, notebooks |
| `pyspark.ml` (`Pipeline`), `tuning`, `evaluation` | `Pipeline`, `CrossValidator`, `ParamGridBuilder`, `RegressionEvaluator` | `modeling.py`, notebooks |
| `pyspark.ml.stat` | `Correlation`, `Summarizer` | PCA notebook |
| pandas | Small result tables, saved as CSV | `feature_selection.py`, notebooks |
| NumPy | Numeric work in the redundancy analysis | PCA notebook |
| Matplotlib | Charts | notebooks |

## 3. Execution environment

### 3.1 Docker cluster

`docker-compose_cluster.yml` starts a Spark standalone cluster from one image
(`spark:4.2.0-java21-python3`):

| Service | Role |
|---|---|
| `spark-master` | Cluster manager. JupyterLab also runs here, so the notebook driver is in this container |
| `spark-worker-a`, `-b`, `-c` | Run the executors: 3 cores and 1 GB each |
| `spark-history-server` | Web UI for finished applications (see the limit below) |

The project folder is mounted at the same path (`/opt/project`) in the master and the workers, so a
relative path to a data file is valid on every node.

### 3.2 Spark session

The final notebook creates its session like this:

```python
spark = (SparkSession.builder
         .appName("airbnb-paris-price")
         .master("spark://spark-master:7077")
         .config("spark.driver.memory", "4g")
         .config("spark.sql.shuffle.partitions", "8")
         .config("spark.ui.showConsoleProgress", "false")
         .getOrCreate())
```

- `master` sends the tasks to the cluster. By default, one application takes all 9 cores, so we run one
  notebook at a time.
- `shuffle.partitions = 8` replaces the default of 200, which is too many for about 40,000 rows.

### 3.3 Local debugging

`uv` provides a local environment with the same PySpark version, to try the functions in `src/`
without the cluster.

**Limit:** `spark-defaults.conf` is in the repository, but the image does not copy it into Spark's
configuration folder. Its event-log settings are therefore not applied, and the history server does not
receive our runs.

## 4. Work steps

1. **Frame the problem.** Question: given a listing's characteristics, what nightly price should it have?
   Regression on `log(price)`. Success criterion: both models must beat the baseline (median price).
   Scope: only `listings.csv`.

2. **Load and describe the data.** Source, snapshot date (September 2026), rows and columns, null
   percentage of each column. The file is read with `multiLine=True` and `escape='"'`, and the row count is
   checked right after loading.  

3. **Clean** ([`src/cleaning.py`](../src/cleaning.py)). Convert `price` from text (`"$120.00"`) to a number, keep prices between
   15 and 1000 € per night, parse `bathrooms_text`, count the amenities, compute the distance to the center of
   Paris, and create `label = log(price)`. Cleaning does not learn anything from the data: no median or mean is
   computed here, so nothing leaks from test to train.

4. **Explore (EDA).** Price percentiles and the price distribution before and after the log. This justifies the
   label.
5. **Choose the features.** In three stages: a rule-based cut of the 90 columns, an iterative Random Forest
   elimination, and a redundancy check (correlation and PCA). The result is **28 final features**. The
   details are in [`0_variable_inventory.md`](0_variable_inventory.md),
   [`1_randomForest_analysis.md`](1_randomForest_analysis.md) and
   [`2_PCA_analysis.md`](2_PCA_analysis.md). The final list is in
   [`src/final_candidate_columns.py`](../src/final_candidate_columns.py).
6. **Build the pipeline and split** ([`src/preprocessing.py`](../src/preprocessing.py),
   [`src/modeling.py`](../src/modeling.py)). Preprocessing stages plus a model in one Spark `Pipeline`. Train / test
   split by hash of the listing `id` (80% / 20%), so every model is tested on the same listings.  
7. **Train the two models with tuning.** Linear Regression (tuned on `regParam`,
   [final_linear_regression.ipynb](../notebooks/scratch/05_final_linear_regression.ipynb)) and Random Forest (tuned on `maxDepth`,
   [final_random_forest.ipynb](../notebooks/scratch/05_final_random_forest.ipynb)), each with a 3-fold `CrossValidator` on the
   training set only.  
8. **Evaluate once on the test set.** Baseline vs Linear Regression vs Random Forest, with RMSE, MAE and R²
   in euros (after `exp()`) and in log price. Tables in [`outputs/results/`](../outputs/results/).  
9. **Interpret.** Random Forest feature importances (what drives the price), predicted vs real price, and
   error analysis by price range, arrondissement and room type. The Linear Regression coefficients are not
   used for this: correlated features make them unstable (e.g. `availability_30` +0.17 but
   `availability_90` −0.16).  
   Charts in [`outputs/figures/`](../outputs/figures/).
10. **Communicate.** Notebook with comments, slides, and a 7-minute talk followed by 5 minutes of questions.

## 5. Spark flow

The whole project in eight steps. Only the training set is used to learn anything; the test set is only
used at the end.

```mermaid
flowchart TD
    A["1. Load<br/>listings.csv"] --> B["2. Clean<br/>clean_candidates()"]
    B --> C["3. Split by hash of id"]
    C -->|"80% train"| D["4. Pipeline + CrossValidator<br/>learn and tune on train only"]
    C -->|"20% test"| F
    D --> E["5. Best model<br/>(a fitted PipelineModel)"]
    E --> F["6. transform(test)<br/>predict log(price)"]
    F --> G["7. exp(prediction)<br/>price in euros"]
    G --> H["8. evaluate()<br/>RMSE, MAE, R² and charts"]
```

What happens inside step 4, the pipeline. Each box takes the output of the previous one:

```mermaid
flowchart LR
    S1["Imputer<br/>nulls → median"] --> S2["StringIndexer<br/>category → number"]
    S2 --> S3["OneHotEncoder<br/>number → 0/1 columns"]
    S3 --> S4["VectorAssembler<br/>columns → one vector"]
    S4 --> S5["StandardScaler<br/>mean 0, std 1"]
    S5 --> S6["Model<br/>Linear Regression or Random Forest"]
```

| Stage | Type | What it does |
|---|---|---|
| `Imputer` | Estimator → model | Learns the median of each numeric column on train and fills the nulls |
| `StringIndexer` | Estimator → model | Learns the categories on train and maps each one to an index (`handleInvalid="keep"` for unseen values) |
| `OneHotEncoder` | Estimator → model | Turns each index into a 0/1 vector (Linear Regression only) |
| `VectorAssembler` | Transformer | Joins all feature columns into one vector column |
| `StandardScaler` | Estimator → model | Learns mean and std on train and standardizes the vector (Linear Regression only) |
| `LinearRegression`, `RandomForestRegressor` | Estimator → model | Learns the model on `label = log(price)` |
| `Pipeline` | Estimator → `PipelineModel` | Chains all the stages, so train and test go through exactly the same steps |
| `CrossValidator` | Estimator → model | Tries each parameter value on 3 folds of train and refits the best one |

- **Transformer:** takes a DataFrame and returns a modified DataFrame (`transform()`).
- **Estimator:** learns from data (`fit()`) and returns a Transformer.
  See the Spark guides on [ML Pipelines](https://spark.apache.org/docs/latest/ml-pipeline.html) and
  [model selection and tuning](https://spark.apache.org/docs/latest/ml-tuning.html).
- **Transformers in our chain.** The preprocessing has five transformation stages. Before `fit()` only
  `VectorAssembler` is a Transformer; the other four are Estimators because they have to learn something from the
  training set. After `fit()`, each of them returns a Transformer (a fitted model), so the trained pipeline applies
  five Transformers to the test set:

  | Stage | Before `fit()` | After `fit()` |
  |---|---|---|
  | `Imputer` | Estimator | `ImputerModel` (Transformer) |
  | `StringIndexer` | Estimator | `StringIndexerModel` (Transformer) |
  | `OneHotEncoder` | Estimator | `OneHotEncoderModel` (Transformer) |
  | `VectorAssembler` | Transformer | Transformer (nothing to learn) |
  | `StandardScaler` | Estimator | `StandardScalerModel` (Transformer) |

- **Two Machine Learning algorithms:** Linear Regression and Random Forest, both Estimators. Each one learns on the
  training set and returns a model that predicts the price.
- **Random Forest** uses the same pipeline without one-hot and without scaling (`one_hot=False, scale=False`, see
  [`build_preprocessing`](../src/preprocessing.py)): trees read the category index directly and are not affected by the scale.
- **No leakage:** everything learned (medians, categories, means) comes from the training set. Inside the
  `CrossValidator`, each fold learns its own.

## 6. Loading and exploration

| Function | What it does for us |
|---|---|
| `spark.read.csv(header=True, multiLine=True, escape='"')` | Reads the file; the descriptions contain line breaks and doubled quotes. All columns are read as text |
| `count()`, `filter()`, `isNotNull()` | Check the number of rows and how many listings have a price |
| `select()`, `show()` | Look at a few raw rows |
| `approxQuantile()` | Price percentiles |
| `rdd.flatMap(...).histogram(40)` | Counts for the price and log(price) histograms; only the counts return to the driver |

Spark is lazy: transformations only build a plan, and the work runs when an action such as `count()`
asks for a result.

## 7. Cleaning ([`src/cleaning.py`](../src/cleaning.py))

`clean_candidates(raw)` builds the 52 candidate features with built-in column functions, without UDFs.

| Task | Our function | Spark functions |
|---|---|---|
| Price text to number | `_parse_price` | `regexp_replace`, `cast` |
| Bathrooms from text | `_parse_bathrooms` | `regexp_extract`, `lower`, `contains`, `when` / `otherwise` |
| `t` / `f` flags to 1 / 0 | `_t_f_to_int` | `when` |
| Distance to the center | `_haversine_km` | `radians`, `sin`, `cos`, `asin`, `sqrt`, `lit` |
| Number of amenities | `_count_amenities` | `from_json`, `size` |
| Review dates to days | `_days_before_scrape` | `to_date`, `datediff` |
| License and host location groups | `_license_type`, `_host_location_group` | `rlike`, `startswith`, `when` |
| Price filter and label | `_keep_priced_rows` | `filter`, `between`, `log` |

Columns are added with `withColumn` and `withColumns`. The constants are fixed in the file, so cleaning
learns nothing from the data.

## 8. Feature selection

| Step | Functions | Spark tools |
|---|---|---|
| Fit / validation split | `split_for_selection()` | `hash`, `abs`, `filter` |
| Random Forest elimination (52 to 28) | `rf_elimination()` | `Pipeline`, `Imputer`, `StringIndexer`, `VectorAssembler`, `RandomForestRegressor`, `featureImportances`, `RegressionEvaluator`, `cache` / `unpersist` |
| Selection rule (within 1% of the best RMSE) | `choose_features()` | pandas on the table of rounds |
| Redundancy check | PCA notebook | `Correlation`, `PCA`, `Summarizer`, `VectorSlicer` |

The 22 and 21 feature sets lost more than the 1% allowed, so both final models use the 28 features
([`final_candidate_columns.py`](../src/final_candidate_columns.py)).

## 9. Split, tuning and evaluation

| Function | Where | What it does |
|---|---|---|
| `split(df)` | `modeling.py` | `abs(hash(id)) % 10`: buckets 0-7 train, 8-9 test |
| `build_preprocessing()` | `preprocessing.py` | Returns the unfitted stages of section 5 |
| `build_pipeline()` | `modeling.py` | Adds the model to those stages in a `Pipeline` |
| `baseline()` | `modeling.py` | `approxQuantile` for the train median, `lit` to predict it |
| `evaluate()` | `modeling.py` | `exp` back to euros, then `RegressionEvaluator` (RMSE, MAE, R²) |
| `describe()` | `modeling.py` | Prints what each fitted stage learned |
| `tune()` | final notebook | `CrossValidator` with 3 folds, seed 42, on train |

`train` and `test` are cached, because cross-validation reads the training set many times.

| Model | Grid (`ParamGridBuilder`) | Chosen |
|---|---|---|
| `LinearRegression` (Ridge) | `regParam`: 0.0001, 0.001, 0.01, 0.1, 1.0 | 0.001 |
| `RandomForestRegressor` (100 trees, `maxBins=64`) | `maxDepth`: 8, 12, 16 | 16 |

Test results ([`final_comparison.csv`](../outputs/results/final_comparison.csv)):

| Model | MAE (€) | RMSE (€) | R² (log price) |
|---|---|---|---|
| Baseline (median) | 132.3 | 194.7 | -0.001 |
| Linear Regression | 76.4 | 125.9 | 0.703 |
| Random Forest | 66.1 | 104.6 | 0.769 |

## 10. Interpretation

| Analysis | Spark tools |
|---|---|
| Feature importances | `bestModel.stages[-1].featureImportances` |
| Predicted vs real price | `sample`, `toPandas` (about 3,000 rows) |
| Errors by arrondissement and room type | `groupBy`, `agg`, `avg`, `abs`, `count`, `join`, `orderBy` |
| Bias by price range | `Bucketizer`, `groupBy`, `collect` |

Spark does the aggregations; only small results go to pandas and Matplotlib for the charts.

## 11. Limits of our Spark use

- The data is small for a cluster (about 40,000 cleaned rows), and the containers share one computer,
  so we do not claim a speed-up.
- We tune one hyperparameter per model.
