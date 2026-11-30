from sklearn.tree import DecisionTreeClassifier


def make_model(seed):
    return DecisionTreeClassifier(max_depth=3, random_state=seed)
