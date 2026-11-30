from .logistic_regression import make_model as make_logistic_regression
from .knn import make_model as make_knn
from .svc import make_model as make_svc
from .decision_tree import make_model as make_decision_tree
from .random_forest import make_model as make_random_forest
from .gaussian_nb import make_model as make_gaussian_nb
from .kmeans import make_model as make_kmeans
from .dbscan import make_model as make_dbscan
from .linear_regression import make_model as make_linear_regression
from .ridge import make_model as make_ridge


def make_models(seed):
    return {
        "logistic_regression": make_logistic_regression(),
        "knn": make_knn(),
        "svc": make_svc(),
        "decision_tree": make_decision_tree(seed),
        "random_forest": make_random_forest(seed),
        "gaussian_nb": make_gaussian_nb(),
    }


def clustering_models(seed):
    return {
        "kmeans": make_kmeans(seed),
        "dbscan": make_dbscan(),
    }


def regression_models():
    return {
        "linear_regression": make_linear_regression(),
        "ridge": make_ridge(),
    }
