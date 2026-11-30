from sklearn.cluster import DBSCAN


def make_model():
    return DBSCAN(eps=0.7, min_samples=5)
