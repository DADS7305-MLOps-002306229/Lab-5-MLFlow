from sklearn.ensemble import RandomForestClassifier


def make_model(seed):
    return RandomForestClassifier(n_estimators=100, random_state=seed)
