
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)

import kagglehub
from kagglehub import KaggleDatasetAdapter

# ---------- Load dataset directly with KaggleHub ----------
def load_data():
    print("Loading dataset from KaggleHub...")
    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        "mlg-ulb/creditcardfraud",
        "creditcard.csv"
    )
    print("Loaded dataset shape:", df.shape)
    return df

def main():
    df = load_data()

    # Convert to NumPy
    data = df.to_numpy(dtype=float)
    X = data[:, :-1]
    y = data[:, -1].astype(int)

    # Quick stats
    n_samples = y.shape[0]
    n_fraud = np.sum(y == 1)
    n_normal = np.sum(y == 0)
    print(f"Total: {n_samples}, Normal: {n_normal}, Fraud: {n_fraud}, Fraud ratio: {n_fraud / n_samples:.8f}")

    # Mean amounts
    amount_col_index = X.shape[1] - 1
    amounts = X[:, amount_col_index]
    print("Mean (normal):", np.mean(amounts[y == 0]))
    print("Mean (fraud):", np.mean(amounts[y == 1]))

    # Simple correlation
    amount_centered = amounts - np.mean(amounts)
    class_centered = y - np.mean(y)
    corr = (amount_centered * class_centered).sum() / (
        np.sqrt((amount_centered**2).sum() * (class_centered**2).sum()) + 1e-12
    )
    print("Correlation between Amount & Class:", corr)

    # Preprocess (scale time & amount)
    time_col_index = 0
    X_proc = X.copy()
    scaler = StandardScaler()
    X_proc[:, [time_col_index, amount_col_index]] = scaler.fit_transform(
        X_proc[:, [time_col_index, amount_col_index]]
    )

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_proc, y, test_size=0.25, stratify=y, random_state=42
    )

    # Train logistic regression
    clf = LogisticRegression(
        solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=42
    )
    clf.fit(X_train, y_train)

    # Predict & evaluate
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix:\n", cm)
    print("Classification report:\n", classification_report(y_test, y_pred, digits=4))
    roc_auc = roc_auc_score(y_test, y_proba)
    print("ROC AUC:", roc_auc)

    # Plot ROC
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    plt.show()

if __name__ == "__main__":
    main()
