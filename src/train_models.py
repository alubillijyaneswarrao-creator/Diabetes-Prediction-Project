import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


def train_models(X_train, y_train):

    logistic_model = LogisticRegression(max_iter=1000)

    logistic_model.fit(X_train, y_train)

    random_forest_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    random_forest_model.fit(X_train, y_train)

    joblib.dump(
        logistic_model,
        "models/logistic_regression_model.pkl"
    )

    joblib.dump(
        random_forest_model,
        "models/random_forest_model.pkl"
    )

    return logistic_model, random_forest_model