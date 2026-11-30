from sklearn.cluster import KMeans


def make_model(seed):
    return KMeans(n_clusters=3, n_init=10, random_state=seed)
