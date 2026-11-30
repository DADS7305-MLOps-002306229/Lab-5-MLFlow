# Lab 5 · Experiment tracking with MLflow and Iris

Train models on the Iris dataset, compare runs in the MLflow UI, and reload a saved model for inference. Iris contains 150 flowers from three species. Each flower has four measurements covering sepal and petal length and width. Scikit-learn includes the dataset, so there is no separate data download.

## What MLflow does in this lab

MLflow records each model fit as a **run**. An **experiment** groups runs that solve the same task. Run parameters capture settings such as the number of neighbors or the train/test split seed. Metrics capture outcomes such as test accuracy or regression error. Artifacts hold files such as confusion matrices and cluster assignments. Predictors also get a model URI for reloading or serving.

| MLflow experiment | What the models do | Models | What to compare |
| --- | --- | --- | --- |
| **Iris Classification** | Predict species from four measurements | Logistic regression, KNN, SVM, decision tree, random forest, Gaussian naive Bayes, and 1D CNN | Test accuracy, macro F1, and confusion matrices |
| **Iris Clustering** | Group flowers by their four standardized measurements | K-means and DBSCAN | Adjusted Rand index, cluster count, noise fraction, and silhouette on assigned points |
| **Iris Regression** | Predict petal length from the other three measurements | Linear regression and ridge | Test MAE and RMSE in centimeters, plus R² |

Classification uses the same stratified 80/20 split across models. Regression uses a shared 80/20 split for its two models. Clustering fits all 150 flowers with measurements only and uses species labels afterward to calculate the adjusted Rand index.

## 1. Set up and train

Run from the repository root. If you already have the `iris-mlflow` environment, activate it and install the requirements in that environment.

```bash
conda create -y -n iris-mlflow python=3.12 pip && conda activate iris-mlflow && python -m pip install -r requirements.txt
```

```bash
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
python train.py --task all
```

The requirements include the CNN dependencies. To run a smaller experiment or a single model:

```bash
python train.py --task classification
python train.py --task clustering
python train.py --task regression
python train.py --model cnn
python train.py --model dbscan
```

Use `python train.py --help` to list all model names. Running `python train.py` defaults to classification.

## 2. Open the MLflow UI

From the same repository root, start the server against the database used for training.

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open [localhost:5000](http://127.0.0.1:5000) and choose an experiment in the sidebar.

| What to see | Where to find it |
| --- | --- |
| Run table | Open **Iris Classification → Runs**. Each row is one model fit. Enable `test_accuracy` and `test_f1_macro` in the column selector if needed. |
| Model comparison | Check the runs you want to compare, click **Compare**, and select `test_accuracy` or `test_f1_macro` in the comparison view. Higher is better for both. |
| CNN learning curve | Open the `cnn` run and select `train_loss` in **Model metrics** or **Metrics**. The horizontal axis is the training epoch. |
| Classification errors | Open a classifier run’s **Artifacts** and select `confusion_matrix.json`. Rows are actual species and columns are predicted species. |
| Cluster membership | Open `cluster_assignments.json` in a clustering run’s **Artifacts**. DBSCAN uses `-1` for noise. |
| Regression errors | Compare the two **Iris Regression** runs by `test_mae`, `test_rmse`, and `test_r2`. Lower MAE and RMSE are better. |

If the experiment list is empty, check that training and the server use the same `mlflow.db` and were started from the repository root.

### MLflow UI screenshots

These screenshots from the MLflow documentation show the experiment’s **Models** tab and the metric chart view. The Iris results below come from this lab’s completed runs. [MLflow Tracking UI documentation](https://mlflow.org/docs/latest/ml/tracking/#explore-runs-models-and-results)

<details open>
<summary>Logged models in an experiment</summary>

![MLflow experiment Models tab with a list of logged models](https://mlflow.org/docs/latest/assets/images/tracking-models-ui-0f88d40c517e103cdead462aab12781a.png)

</details>

<details open>
<summary>Training metrics chart</summary>

![MLflow Tracking UI displaying training metrics as line charts](https://mlflow.org/docs/latest/assets/images/tracking-metrics-ui-temp-ffc0da57b388076730e20207dbd7f9c4.png)

</details>

<details open>
<summary>Compare selected runs in chart view</summary>

![MLflow Compare Runs showing metrics from multiple runs plotted by epoch](https://mlflow.org/assets/images/compare-ea0bead7c1244ca8868d1f039c791ac4.png)

Open **Runs**, select the runs to compare, then choose **Compare** and switch to **Chart** mode. For Iris, use `test_accuracy` and `test_f1_macro` to compare classifiers. Select `train_loss` to inspect the CNN’s per-epoch series. [MLflow run-comparison example](https://mlflow.org/blog/deep-learning-part-2)

</details>

## Example results

These charts were exported from completed runs in the local MLflow tracking database. They show the same metrics you can inspect in the UI.

The table shows the latest completed run for each classifier in the lab database.

| Run | Status | Test accuracy | Macro F1 |
| --- | --- | ---: | ---: |
| `decision_tree` | Finished | 0.967 | 0.967 |
| `gaussian_nb` | Finished | 0.967 | 0.967 |
| `svc` | Finished | 0.967 | 0.967 |
| `cnn` | Finished | 0.933 | 0.933 |
| `knn` | Finished | 0.933 | 0.933 |
| `logistic_regression` | Finished | 0.933 | 0.933 |
| `random_forest` | Finished | 0.900 | 0.900 |

![Accuracy and macro F1 for seven Iris classifiers](docs/images/classification.png)

Accuracy measures the share of correct predictions. Macro F1 gives each species equal weight. With 30 flowers in the test set, one changed prediction moves accuracy by about 3.3 percentage points.

![CNN training loss over 40 epochs](docs/images/cnn-loss.png)

Training loss shows how the CNN fits the training data. Use the held-out metrics from the comparison above to assess its predictions on the test set.

The same export includes these clustering and regression runs.

| Run | Selected logged results |
| --- | --- |
| `kmeans` | 3 clusters · 0% noise · adjusted Rand index 0.620 |
| `dbscan` | 2 clusters · 4% noise · adjusted Rand index 0.540 |
| `linear_regression` | RMSE 0.361 cm · R² 0.960 |
| `ridge` | RMSE 0.359 cm · R² 0.961 |

## 3. Reload or serve a classifier

Training prints a model URI such as `models:/m-...`. In a second terminal at the repository root, activate the same environment, set the tracking URI, and substitute the actual classifier URI below.

```bash
conda activate iris-mlflow
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
python predict.py 'models:/m-...'
mlflow models serve -m 'models:/m-...' --env-manager local --host 127.0.0.1 --port 5001
```

With the serving process running, send a sample from another terminal at the repository root.

```bash
curl --fail-with-body http://127.0.0.1:5001/invocations \
  -H 'Content-Type: application/json' \
  --data-binary @examples/request.json
```

The API returns numeric species labels. `0` is setosa, `1` is versicolor, and `2` is virginica.

## Repository layout

```text
.
├── README.md
├── train.py                  # CLI for one model, one task, or all models
├── additional_tasks.py       # Clustering, regression, and artifact saving
├── predict.py                # Load a classifier by its MLflow model URI
├── requirements.txt          # Includes PyTorch and skorch for the CNN
├── models/
│   ├── __init__.py            # Model factories used by train.py
│   ├── cnn.py
│   ├── dbscan.py
│   ├── decision_tree.py
│   ├── gaussian_nb.py
│   ├── kmeans.py
│   ├── knn.py
│   ├── linear_regression.py
│   ├── logistic_regression.py
│   ├── random_forest.py
│   ├── ridge.py
│   └── svc.py
├── examples/
│   └── request.json          # Sample request for a served classifier
├── docs/
│   └── images/               # Charts from this lab’s tracked runs
├── artifacts/                # Generated fitted estimators
│   └── <model>/<run_id>/model.joblib
├── mlflow.db                 # Generated SQLite tracking database
└── mlruns/                   # Generated MLflow artifacts and logged models
```

Each new run writes its fitted estimator and any preprocessing to `artifacts/<model>/<run_id>/model.joblib`. The SQLite database holds run metadata and metrics. MLflow also stores artifacts for browsing and predictors for loading by model URI.

Based on the experiment-tracking workflow in [MLflow Lab 1](https://www.mlwithramin.com/blog/mlflow-lab1).
