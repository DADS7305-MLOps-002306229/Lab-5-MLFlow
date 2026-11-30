import argparse

import mlflow.pyfunc
from sklearn.datasets import load_iris


def main():
    parser = argparse.ArgumentParser(description="Reload an MLflow model and predict.")
    parser.add_argument("model_uri", help="Model URI printed by the training command.")
    args = parser.parse_args()

    iris = load_iris(as_frame=True)
    # Pick one example per species from the dataset.
    samples = iris.data.iloc[[0, 50, 100]]
    model = mlflow.pyfunc.load_model(args.model_uri)
    print([str(iris.target_names[int(label)]) for label in model.predict(samples)])


if __name__ == "__main__":
    main()
