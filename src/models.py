"""Models compared in this project. All of them run on CPU in a few minutes."""
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42


def logistic_baseline():
    # raw pixels -> standardize -> logistic regression
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"),
    )


def pca_svm():
    # PCA keeps the main shape information, RBF SVM handles non-linear boundary
    return make_pipeline(
        StandardScaler(),
        PCA(n_components=60, random_state=SEED),
        SVC(C=3.0, kernel="rbf", gamma="scale",
            class_weight="balanced", random_state=SEED),
    )


def mlp():
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(256, 64), alpha=1e-3,
                      early_stopping=True, max_iter=200, random_state=SEED),
    )


MODELS = {
    "logistic_regression": logistic_baseline,
    "pca_svm": pca_svm,
    "mlp": mlp,
}
