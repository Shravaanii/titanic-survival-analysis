# clean_data.py
# loads the raw titanic data, fills missing values, adds new features
# and saves the result to data/titanic_clean.csv
#
# run from the project folder:  python src/clean_data.py

import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE, "data", "titanic.csv")
CLEAN_PATH = os.path.join(BASE, "data", "titanic_clean.csv")


def load_raw():
    return pd.read_csv(RAW_PATH)


def get_title(names):
    # names look like "Braund, Mr. Owen Harris" -> take the part between ", " and "."
    title = names.str.extract(r",\s*([^\.]+)\.")[0].str.strip()
    title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    # everything uncommon (Dr, Rev, Col, Countess...) goes into one group
    title[~title.isin(["Mr", "Mrs", "Miss", "Master"])] = "Rare"
    return title


def check_missing(df):
    print("missing values:")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    for col, n in missing.items():
        print(f"  {col}: {n} ({n / len(df) * 100:.1f}%)")
    print("duplicate rows:", df.duplicated().sum())
    print("fare = 0:", (df["Fare"] == 0).sum())


def fill_missing(df):
    df = df.copy()

    # embarked: only 2 missing, fill with S (most people boarded at southampton)
    df["Embarked"] = df["Embarked"].fillna("S")

    # age: fill with the median age of people with the same title
    # (one overall median doesn't work, Master = young boys, median 3.5 vs Mr = 30)
    df["Title"] = get_title(df["Name"])
    df["Age_missing"] = df["Age"].isnull().astype(int)
    title_median = df.groupby("Title")["Age"].transform("median")
    df["Age"] = df["Age"].fillna(title_median)

    # cabin: 77% missing, too much to fill -> just keep if it's known or not
    df["Has_cabin"] = df["Cabin"].notnull().astype(int)
    df["Deck"] = df["Cabin"].str[0].fillna("Unknown")

    return df


def add_features(df):
    df = df.copy()
    df["Family_size"] = df["SibSp"] + df["Parch"] + 1
    df["Alone"] = (df["Family_size"] == 1).astype(int)
    df["Family_group"] = pd.cut(df["Family_size"], bins=[0, 1, 4, 20],
                                labels=["Alone", "Small (2-4)", "Large (5+)"])
    df["Age_group"] = pd.cut(df["Age"], bins=[0, 12, 18, 35, 60, 100],
                             labels=["0-12", "13-18", "19-35", "36-60", "60+"])
    df["Fare_band"] = pd.qcut(df["Fare"], 4, labels=["Low", "Mid-low", "Mid-high", "High"])
    df["Fare_log"] = np.log1p(df["Fare"])
    df["Sex_num"] = (df["Sex"] == "female").astype(int)
    return df


def main():
    df = load_raw()
    print("raw data:", df.shape)
    check_missing(df)

    df = fill_missing(df)
    print("\nmedian age per title:")
    print(df[df["Age_missing"] == 0].groupby("Title")["Age"].median())

    df = add_features(df)
    print("\nmissing after cleaning:", df[["Age", "Embarked", "Fare"]].isnull().sum().sum())

    df.to_csv(CLEAN_PATH, index=False)
    print("saved", CLEAN_PATH, df.shape)


if __name__ == "__main__":
    main()
