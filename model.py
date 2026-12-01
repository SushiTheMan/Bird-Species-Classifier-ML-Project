from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

def build_model(classifier="svm"):
    if classifier == "svm":
        estimator = LinearSVC(C=0.005, dual=False, random_state=42, max_iter=20000)
    elif classifier == "torch":
        from torch_classifier import TorchClassifier
        estimator = TorchClassifier()
    else:
        raise ValueError(f"Unknown classifier: {classifier}")

    return Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("clf", estimator)
    ])
