import joblib
import numpy as np


def predict_diabetes(input_data):

    model = joblib.load(
        "models/random_forest_model.pkl"
    )

    sample = np.array(input_data).reshape(1, -1)

    prediction = model.predict(sample)

    if prediction[0] == 1:
        return "Diabetic"

    return "Non-Diabetic"