# eda.py
# makes all the survival charts and prints the survival rates behind them
# charts are saved in images/
#
# run after clean_data.py:  python src/eda.py

import os
import matplotlib
matplotlib.use("Agg")   # just save the charts, don't open windows
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(BASE, "data", "titanic_clean.csv")
IMG_DIR = os.path.join(BASE, "images")

sns.set_theme(style="whitegrid")


def save(name):
    os.makedirs(IMG_DIR, exist_ok=True)
    plt.savefig(os.path.join(IMG_DIR, name), bbox_inches="tight")
    plt.close()


def rate_table(df, col):
    # survival rate and number of people in each group
    t = df.groupby(col, observed=True)["Survived"].agg(["mean", "count"])
    t["mean"] = t["mean"].round(3)
    return t


def bar_rate(df, col, title, filename, order=None):
    ax = sns.barplot(data=df, x=col, y="Survived", errorbar=None, order=order)
    ax.bar_label(ax.containers[0], fmt="%.2f")
    plt.axhline(df["Survived"].mean(), color="gray", linestyle="--", linewidth=1)
    plt.ylabel("Survival rate")
    plt.title(title)
    save(filename)


def survived_count(df):
    sns.countplot(data=df, x="Survived")
    plt.xticks([0, 1], ["Died", "Survived"])
    plt.title("Survived vs died")
    save("survived_count.png")


def missing_values(raw):
    pct = (raw.isnull().sum() / len(raw) * 100)
    pct = pct[pct > 0].sort_values()
    pct.plot(kind="barh", figsize=(7, 3))
    plt.xlabel("% missing")
    plt.title("Missing values")
    save("missing_values.png")


def class_and_sex(df):
    sns.barplot(data=df, x="Pclass", y="Survived", hue="Sex", errorbar=None)
    plt.ylabel("Survival rate")
    plt.title("Survival by class and sex")
    save("survival_class_sex.png")
    print(pd.crosstab(df["Pclass"], df["Sex"], values=df["Survived"], aggfunc="mean").round(2))


def age(df):
    # only real ages here, the filled ones would make a fake spike at the title medians
    real = df[df["Age_missing"] == 0]
    sns.histplot(data=real, x="Age", hue="Survived", bins=30, multiple="stack")
    plt.title("Age distribution (survived vs died)")
    save("age_distribution.png")

    order = ["0-12", "13-18", "19-35", "36-60", "60+"]
    bar_rate(real, "Age_group", "Survival by age group (real ages only)",
             "survival_by_age_group.png", order=order)
    print(rate_table(real, "Age_group"))
    print("survival when age was missing:", round(df[df["Age_missing"] == 1]["Survived"].mean(), 3))


def fare(df):
    sns.boxplot(data=df[df["Fare"] > 0], x="Pclass", y="Fare")
    plt.yscale("log")
    plt.title("Fare by class (log scale, fare 0 removed)")
    save("fare_by_class.png")
    print(df.groupby("Pclass")["Fare"].median())

    bar_rate(df, "Fare_band", "Survival by fare band", "survival_by_fare.png",
             order=["Low", "Mid-low", "Mid-high", "High"])
    print(rate_table(df, "Fare_band").reindex(["Low", "Mid-low", "Mid-high", "High"]))


def fare_outliers(df):
    # IQR rule: anything above Q3 + 1.5*IQR counts as an outlier
    q1 = df["Fare"].quantile(0.25)
    q3 = df["Fare"].quantile(0.75)
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr
    out = df[df["Fare"] > upper]

    print(f"Q1 = {q1:.2f}, Q3 = {q3:.2f}, IQR = {iqr:.2f}, upper limit = {upper:.2f}")
    print(f"fare outliers: {len(out)} of {len(df)} passengers")
    print("outliers by class:")
    print(out["Pclass"].value_counts().sort_index())
    print("survival rate - outliers:", round(out["Survived"].mean(), 3),
          "| everyone else:", round(df[df["Fare"] <= upper]["Survived"].mean(), 3))
    # these are real expensive tickets (mostly 1st class), not data errors,
    # so I'm keeping them. removing them would delete half of 1st class.

    sns.boxplot(data=df, x="Fare")
    plt.axvline(upper, color="red", linestyle="--", linewidth=1, label=f"IQR upper limit ({upper:.0f})")
    plt.legend()
    plt.title(f"Fare outliers ({len(out)} passengers above the IQR limit)")
    save("fare_outliers.png")


def embarked(df):
    bar_rate(df, "Embarked", "Survival by port (C=Cherbourg, Q=Queenstown, S=Southampton)",
             "survival_by_port.png", order=["C", "Q", "S"])
    print(rate_table(df, "Embarked"))
    print("class mix per port:")
    print(pd.crosstab(df["Embarked"], df["Pclass"], normalize="index").round(2))


def correlation(df):
    cols = ["Survived", "Pclass", "Sex_num", "Age", "Fare", "SibSp", "Parch",
            "Family_size", "Has_cabin"]
    plt.figure(figsize=(9, 7))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation heatmap")
    save("correlation_heatmap.png")
    print(df[cols].corr()["Survived"].drop("Survived").sort_values().round(2))


def main():
    df = pd.read_csv(CLEAN_PATH)
    raw = pd.read_csv(os.path.join(BASE, "data", "titanic.csv"))
    print("overall survival rate:", round(df["Survived"].mean(), 3))

    missing_values(raw)
    survived_count(df)

    print("\n--- sex ---")
    bar_rate(df, "Sex", "Survival rate by sex", "survival_by_sex.png")
    print(rate_table(df, "Sex"))

    print("\n--- class ---")
    bar_rate(df, "Pclass", "Survival rate by class", "survival_by_class.png")
    print(rate_table(df, "Pclass"))

    print("\n--- class + sex ---")
    class_and_sex(df)

    print("\n--- age ---")
    age(df)

    print("\n--- family size ---")
    bar_rate(df, "Family_group", "Survival by family size", "survival_by_family.png",
             order=["Alone", "Small (2-4)", "Large (5+)"])
    print(rate_table(df, "Family_size"))

    print("\n--- title ---")
    bar_rate(df, "Title", "Survival by title", "survival_by_title.png",
             order=["Mrs", "Miss", "Master", "Rare", "Mr"])
    print(rate_table(df, "Title"))

    print("\n--- deck (only people with a known cabin) ---")
    print(rate_table(df[df["Has_cabin"] == 1], "Deck"))

    print("\n--- fare ---")
    fare(df)

    print("\n--- fare outliers ---")
    fare_outliers(df)

    print("\n--- port ---")
    embarked(df)

    print("\n--- correlation with survived ---")
    correlation(df)

    print("\ncharts saved in", IMG_DIR)


if __name__ == "__main__":
    main()
