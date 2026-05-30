from src.data_preprocessing import load_and_preprocess_data
from src.train_models import train_models
from src.evaluate_models import evaluate_model

import matplotlib.pyplot as plt
import os


def main():

    dataset_path = "dataset/diabetes.csv"

    X_train, X_test, y_train, y_test, scaler = (
        load_and_preprocess_data(dataset_path)
    )

    logistic_model, random_forest_model = (
        train_models(X_train, y_train)
    )

    logistic_accuracy = evaluate_model(
        logistic_model,
        X_test,
        y_test,
        "Logistic Regression"
    )

    random_forest_accuracy = evaluate_model(
        random_forest_model,
        X_test,
        y_test,
        "Random Forest"
    )

    print("\n")
    print("=" * 50)

    if logistic_accuracy > random_forest_accuracy:
        print("Best Model: Logistic Regression")
    else:
        print("Best Model: Random Forest")

    print("=" * 50)

    # Create outputs folder
    os.makedirs("outputs", exist_ok=True)

    # Model Comparison Graph
    models = [
        "Logistic Regression",
        "Random Forest"
    ]

    accuracies = [
        logistic_accuracy,
        random_forest_accuracy
    ]

    plt.figure(figsize=(8, 5))

    plt.bar(models, accuracies)

    plt.title("Model Accuracy Comparison")
    plt.ylabel("Accuracy")

    plt.savefig(
        "outputs/model_comparison.png"
    )

    plt.close()

    print("\nGraphs saved successfully!")

    print(
        "outputs/logistic_regression_confusion_matrix.png"
    )

    print(
        "outputs/random_forest_confusion_matrix.png"
    )

    print(
        "outputs/model_comparison.png"
    )


if __name__ == "__main__":
    main()