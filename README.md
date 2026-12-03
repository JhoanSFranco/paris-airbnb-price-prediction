# Airbnb Paris: how much should a night cost?

Price prediction for Paris Airbnb listings using Spark MLlib, developed for the UE IBDS Big Data course.

**Authors**

- Jhoan Sebastian Franco ([@JhoanSFranco](https://github.com/JhoanSFranco))
- Rafael Paz ([@rafael-pf](https://github.com/rafael-pf))

**Repo**
- [GitHub Repo](https://github.com/JhoanSFranco/pipeline-spark-ML)

## Technologies used

| Technology | Use in the project |
|---|---|
| Apache Spark 4.2.0 (PySpark, Spark MLlib) | Data cleaning, ML pipelines, tuning and evaluation |
| Python 3 | Language for the code in `src/` and the notebooks |
| Java 21 | Runtime for Spark in the Docker image |
| Docker and Docker Compose | Local Spark cluster (master, 3 workers, history server) |
| JupyterLab | Server where the notebooks are run |
| pandas, NumPy, Matplotlib | Result tables, numeric support and charts |
| uv | Optional local environment to debug the functions in `src/` |
| Git and GitHub | Version control and team work |

## What we do

We predict the nightly price of Airbnb listings in Paris from their characteristics like (capacity, location, room and property type, amenities, availability, reviews, license type).

- **Dataset:** [Inside Airbnb](https://insideairbnb.com/fr/get-the-data/), Paris, `listings.csv` (detailed listings file), snapshot of September 2026.

- **Task:** regression. The target is `log(price)`, because prices are strongly right-skewed. Metrics are
  reported in euros and in log price.
- **Spark ML chain:** cleaning, then a `Pipeline` of transformers (`Imputer`, `StringIndexer`,
  `OneHotEncoder`, `VectorAssembler`, `StandardScaler`) and an estimator, tuned with `CrossValidator`.
- **Models:** Linear Regression (Ridge, tuned on `regParam`) and Random Forest (tuned on `maxDepth`),
  both on the same 28 features, compared with a baseline that always predicts the median price.
- **Evaluation:** a fixed 80% / 20% train / test split by hash of the listing `id`, so every model is tested
  on exactly the same listings. Hyperparameters are chosen on the training set only; the test set is used once.

## Work steps

1. **Frame the problem.** Question: given a listing's characteristics, what nightly price should it have?
   Regression on `log(price)`. Success criterion: both models must beat the baseline (median price).
   Scope: only `listings.csv`.

2. **Load and describe the data.** Source, snapshot date (September 2026), rows and columns, null
   percentage of each column. The file is read with `multiLine=True` and `escape='"'`, and the row count is
   checked right after loading.  

3. **Clean** ([`src/cleaning.py`](src/cleaning.py)). Convert `price` from text (`"$120.00"`) to a number, keep prices between
   15 and 1000 € per night, parse `bathrooms_text`, count the amenities, compute the distance to the center of
   Paris, and create `label = log(price)`. Cleaning does not learn anything from the data: no median or mean is
   computed here, so nothing leaks from test to train.

4. **Explore (EDA).** Price before and after the log, price by room type, by arrondissement and against
   the number of guests. These charts justify the label and the features.
5. **Choose the features.** In three stages: a rule-based cut of the 90 columns, an iterative Random Forest
   elimination, and a redundancy check (correlation and PCA). The result is **28 final features**. The
   details are in [`docs/0_variable_inventory.md`](docs/0_variable_inventory.md),
   [`docs/1_randomForest_analysis.md`](docs/1_randomForest_analysis.md) and
   [`docs/2_PCA_analysis.md`](docs/2_PCA_analysis.md). The final list is in
   [`src/final_candidate_columns.py`](src/final_candidate_columns.py).
6. **Build the pipeline and split** ([`src/preprocessing.py`](src/preprocessing.py),
   [`src/modeling.py`](src/modeling.py)). Preprocessing stages plus a model in one Spark `Pipeline`. Train / test
   split by hash of the listing `id` (80% / 20%), so every model is tested on the same listings.  
7. **Train the two models with tuning.** Linear Regression (tuned on `regParam`,
   [final_linear_regression.ipynb](notebooks/scratch/05_final_linear_regression.ipynb)) and Random Forest (tuned on `maxDepth`,
   [final_random_forest.ipynb](notebooks/scratch/05_final_random_forest.ipynb)), each with a 3-fold `CrossValidator` on the
   training set only.  
8. **Evaluate once on the test set.** Baseline vs Linear Regression vs Random Forest, with RMSE, MAE and R²
   in euros (after `exp()`) and in log price. Tables in [`outputs/results/`](outputs/results/).  
9. **Interpret.** Random Forest feature importances (what drives the price), predicted vs real price, and
   error analysis by price range, arrondissement and room type. The Linear Regression coefficients are not
   used for this: correlated features make them unstable (e.g. `availability_30` +0.17 but
   `availability_90` −0.16).  
   Charts in [`outputs/figures/`](outputs/figures/).
10. **Communicate.** Notebook with comments, slides, and a 7-minute talk followed by 5 minutes of questions.

## Spark flow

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
  [`build_preprocessing`](src/preprocessing.py)): trees read the category index directly and are not affected by the scale.
- **No leakage:** everything learned (medians, categories, means) comes from the training set. Inside the
  `CrossValidator`, each fold learns its own.

## Repository layout

| Path | Content |
|---|---|
| [`src/`](src/) | Cleaning, preprocessing, feature lists and modeling helpers (`split`, `evaluate`, `baseline`) |
| [`notebooks/`](notebooks/) | The final notebook `airbnb_price_prediction.ipynb` (`scratch/` has the exploration and the final LR / RF notebooks) |
| [`outputs/figures/`](outputs/figures/), [`outputs/results/`](outputs/results/) | Charts and metric tables produced by the notebooks |
| [`docs/`](docs/) | Project plan, variable inventory, RF and PCA analyses |
| `data/` | Datasets (**not in git**, see below) |
| [`Dockerfile`](Dockerfile), [`docker-compose_cluster.yml`](docker-compose_cluster.yml) | Spark 4.2 cluster with JupyterLab |

````text
pipeline-spark-ML/
├── README.md
├── Dockerfile                      # Spark 4.2 + Java 21 + Python + JupyterLab
├── docker-compose_cluster.yml      # master (with Jupyter), 3 workers, history server
├── start-spark.sh                  # container entrypoint (master / worker / history)
├── start-env.sh                    # unused template
├── spark-defaults.conf
├── pyproject.toml / uv.lock        # Python dependencies
├── apps/                           # small Spark test scripts
├── data/                           # NOT in git: download it, see "Installation"
│   ├── raw/listings.csv            # full Inside Airbnb Paris file
│   └── sample/listings_sample.csv  # small sample (FAST_MODE = True)
├── src/                            # reusable code, imported by the notebooks
│   ├── cleaning.py                 # clean() / clean_candidates()
│   ├── preprocessing.py            # Imputer, StringIndexer, OneHotEncoder, Assembler, Scaler
│   ├── final_candidate_columns.py  # FINAL_FEATURES (the 28) and categorical list
│   ├── feature_selection.py        # RF-based feature elimination
│   └── modeling.py                 # split (hash of id), baseline, evaluate, build_pipeline
├── notebooks/
│   ├── airbnb_price_prediction.ipynb   # the final notebook (deliverable)
│   └── scratch/                    # exploration + final models
│       ├── 05_final_linear_regression.ipynb
│       └── 05_final_random_forest.ipynb
├── outputs/
│   ├── figures/                    # charts for the slides (EDA, LR, RF, PCA)
│   └── results/                    # metric tables (.csv)
└── docs/                           # project plan, variable inventory, RF and PCA analyses
````

## Installation and run

### Requirements

- [Docker](https://docs.docker.com/get-docker/) with Docker Compose v2
- About 8 GB of free RAM for the cluster (3 workers with 2 GB each, plus the master). On macOS, give
  Docker Desktop at least 8 GB of memory (Settings → Resources)
- Free ports: `8888`, `9080`, `4040`, `7077`, `18080`

### 1. Get the code and the data

```bash
git clone https://github.com/JhoanSFranco/pipeline-spark-ML.git
cd pipeline-spark-ML
```

The datasets are not stored in git. Download our copy of the Inside Airbnb Paris file (snapshot scraped
2026-09-18 to 2026-09-22) from this
[Google Drive folder](https://drive.google.com/drive/folders/1JFNUDADQgEChicCLoF7fwE-McGtsyY7M?usp=sharing)
and place its content in `data/`:

```text
data/raw/listings.csv              # full file, 77,149 listings (FAST_MODE = False, official results)
data/sample/listings_sample.csv    # 5,000-row sample (FAST_MODE = True, quick check)
```

Use this copy rather than the Inside Airbnb website: the site replaces its snapshot every few months, and a
newer file gives different numbers. To check that you have the right files (macOS: `shasum -a 256`,
Linux: `sha256sum`):

```text
70e1131d63b357fd3b92321b51429808bb69d795d2884ca6da6b9d0275d86a4e  data/raw/listings.csv
c0ca3ac86867df2d81f8d7859aad4dd7a1ad59b5320366b4555419d3b56fab5c  data/sample/listings_sample.csv
```

> The file has line breaks and doubled quotes inside text fields. Do not open and re-save it in an editor.
> The notebooks read it with `multiLine=True` and `escape='"'`.

### 2. Build and start the containers

```bash
docker compose -f docker-compose_cluster.yml build
docker compose -f docker-compose_cluster.yml up -d
```

On Linux, if your user id is not 1000, set it first so files written to the repository belong to you:
`HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose -f docker-compose_cluster.yml up -d`.

### 3. Open JupyterLab and run the notebook

Open <http://localhost:8888> (no password) and run, with **Restart & Run All**:

```text
notebooks/airbnb_price_prediction.ipynb
```

The notebook is saved with the outputs of the official run, so the results can be read without running it.
In its config cell (section 2), `FAST_MODE = False` runs on the full data, as for the official results
(about 25 minutes, most of it the Random Forest cross-validation); `FAST_MODE = True` runs on the sample in
about 3 minutes, only to check that everything works, and writes nothing to `outputs/`.

Other interfaces: Spark master UI <http://localhost:9080>, running application <http://localhost:4040>,
history server <http://localhost:18080>.

### 4. Stop

```bash
docker compose -f docker-compose_cluster.yml down
```

### Local debugging with uv (optional)

We use [uv](https://docs.astral.sh/uv/) as a quick way to try and debug the Spark functions in [`src/`](src/)
locally, without starting the cluster. The notebooks are run on the JupyterLab server of the Docker cluster
(steps 2 and 3).

A local run needs Java installed. `uv.lock` pins the same PySpark version as the cluster (4.2.0).

```bash
uv sync
uv run python -c "import src.cleaning, src.preprocessing, src.modeling; print('ok')"
```

## Use of AI

We used Claude ([Claude Code](https://claude.com/claude-code), by Anthropic) as an assistant during the project. Its use was limited to:

- explaining concepts (cross-validation, regularization, how to read coefficients and error charts, use of Spark MLlib, etc.).

- helping to write and review code in the notebooks and documentation.

- helping to draft the text comments for the charts and the conclusion.

All code was run and checked by us, and the modeling decisions (the 28 features, the validation protocol,
the choice of models and hyperparameter grids) were made by the team. 


