# model.py
# predicts survival with logistic regression and a random forest
# and compares them with two simple baselines
#
# run:  python src/model.py

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

from clean_data import get_title, load_raw

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DIR = os.path.join(BASE, "images")

FEATURES = ["Pclass", "Sex", "Age", "Fare_log", "Family_size", "Alone", "Has_cabin",
            "Embarked", "Title"]
CATEGORICAL = ["Sex", "Embarked", "Title", "Pclass"]


def prepare_raw():
    # start from the RAW data, so age gets filled after the split (no leakage)
    df = load_raw()
    df["Title"] = get_title(df["Name"])
    df["Embarked"] = df["Embarked"].fillna("S")
    df["Family_size"] = df["SibSp"] + df["Parch"] + 1
    df["Alone"] = (df["Family_size"] == 1).astype(int)
    df["Has_cabin"] = df["Cabin"].notnull().astype(int)
    df["Fare_log"] = np.log1p(df["Fare"])
    return df


def fill_age(X_train, X_test):
    # title medians come from the training set only
    medians = X_train.groupby("Title")["Age"].median()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train["Age"] = X_train["Age"].fillna(X_train["Title"].map(medians))
    X_test["Age"] = X_test["Age"].fillna(X_test["Title"].map(medians))
    return X_train, X_test


def encode(X_train, X_test):
    X_train = pd.get_dummies(X_train, columns=CATEGORICAL, drop_first=True)
    X_test = pd.get_dummies(X_test, columns=CATEGORICAL, drop_first=True)
    # make sure test has the same columns as train
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
    return X_train, X_test


def plot_confusion(y_test, pred):
    sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt="d", cmap="Blues",
                xticklabels=["Died", "Survived"], yticklabels=["Died", "Survived"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion matrix - logistic regression")
    plt.savefig(os.path.join(IMG_DIR, "confusion_matrix.png"), bbox_inches="tight")
    plt.close()


def plot_coefficients(model, columns):
    # Master is the baseline title (get_dummies drops the first one),
    # so the Title_ bars are compared to boys
    coef = pd.Series(model.coef_[0], index=columns).sort_values()
    coef.plot(kind="barh", figsize=(7, 6))
    plt.title("Logistic regression coefficients")
    plt.xlabel("coefficient (positive = more likely to survive)")
    plt.savefig(os.path.join(IMG_DIR, "lr_coefficients.png"), bbox_inches="tight")
    plt.close()
    return coef


def plot_rf_importance(model, columns):
    imp = pd.Series(model.feature_importances_, index=columns).sort_values()
    imp.plot(kind="barh", figsize=(7, 6))
    plt.title("Random forest feature importance")
    plt.savefig(os.path.join(IMG_DIR, "rf_importance.png"), bbox_inches="tight")
    plt.close()
    return imp


def main():
    df = prepare_raw()
    X = df[FEATURES]
    y = df["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_test = fill_age(X_train, X_test)
    X_train, X_test = encode(X_train, X_test)
    print("train:", X_train.shape, " test:", X_test.shape)

    # baselines
    print("\nbaseline (everyone dies):", round(1 - y_test.mean(), 3))
    gender_pred = (X_test["Sex_male"] == 0).astype(int)
    print("women survive, men die:  ", round(accuracy_score(y_test, gender_pred), 3))

    # logistic regression (needs scaling)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=1000)
    lr_cv = cross_val_score(lr, X_train_s, y_train, cv=5).mean()
    lr.fit(X_train_s, y_train)
    lr_pred = lr.predict(X_test_s)
    print(f"\nlogistic regression: cv {lr_cv:.3f} | test {accuracy_score(y_test, lr_pred):.3f}")

    # random forest (no scaling needed)
    rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    rf_cv = cross_val_score(rf, X_train, y_train, cv=5).mean()
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    print(f"random forest:       cv {rf_cv:.3f} | test {accuracy_score(y_test, rf_pred):.3f}")

    print("\nlogistic regression report:")
    print(classification_report(y_test, lr_pred, target_names=["Died", "Survived"]))

    os.makedirs(IMG_DIR, exist_ok=True)
    plot_confusion(y_test, lr_pred)
    coef = plot_coefficients(lr, X_train.columns)
    imp = plot_rf_importance(rf, X_train.columns)

    print("coefficients (most negative / most positive):")
    print(coef.round(2).head(4).to_string())
    print(coef.round(2).tail(4).to_string())
    print("\ntop random forest features:")
    print(imp.sort_values(ascending=False).round(3).head(5).to_string())


if __name__ == "__main__":
    main()
