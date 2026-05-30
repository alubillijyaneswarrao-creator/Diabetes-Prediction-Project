from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns
import os


def evaluate_model(model, X_test, y_test, model_name):
    print("EVALUATION FUNCTION EXECUTED")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"\n{model_name}")
    print("=" * 40)

    print("Accuracy:")
    print(accuracy)

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, predictions)
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    os.makedirs("outputs", exist_ok=True)

    plt.figure(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    filename = (
        model_name.lower()
        .replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.savefig(f"outputs/{filename}")

    plt.close()

    return accuracy