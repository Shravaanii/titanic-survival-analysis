# Titanic Survival Analysis

EDA on the Titanic dataset to see which passengers survived and why, plus a simple model to predict survival.

Dataset: [Kaggle Titanic](https://www.kaggle.com/c/titanic/data) (train.csv, 891 passengers)

## What I did

- checked missing values (Cabin 77%, Age 20%, Embarked 2 rows)
- filled Age using the median age for each title (Mr, Mrs, Miss, Master) instead of one median for everyone
- checked Fare for outliers with the IQR method (116 passengers) and kept them, since they are real 1st class tickets, not errors
- made new features: Title, Family_size, Alone, Has_cabin, Deck, age groups, fare bands
- looked at survival by sex, class, age, family size, title, fare and port
- trained logistic regression and random forest to predict survival (age is filled after the train/test split so there's no leakage)

## Findings

- 74% of women survived vs 19% of men, so sex was the biggest factor
- 1st class 63%, 2nd class 47%, 3rd class 24%
- almost all 1st and 2nd class women survived, while 2nd and 3rd class men were around 15%
- kids under 12 had the best survival rate (58%). Boys (Master) 57% vs adult men (Mr) 16%
- small families (2-4) did best (58%), people alone 30%, big families (5+) only 16%
- the 116 fare "outliers" are mostly 1st class (104) and survived at 68%, so removing them would throw away important data
- Cherbourg passengers seemed to survive more, but that's because half of them were 1st class
- logistic regression got ~84% accuracy on the test set (guessing everyone died gives ~61%, women survive / men die gives ~78%)

![class and sex](images/survival_class_sex.png)

![family size](images/survival_by_family.png)

## Model results

| model | 5-fold CV (train) | test accuracy |
|---|---|---|
| everyone dies | - | 61.5% |
| women survive, men die | - | 77.7% |
| logistic regression | 82.2% | 84.4% |
| random forest | 82.3% | 81.6% |

Went with logistic regression, it's as good as the random forest and easier to explain.

## Files

```
data/titanic.csv             original data
data/titanic_clean.csv       cleaned data (made by clean_data.py)
src/clean_data.py            missing values + new features
src/eda.py                   all the charts + survival rates
src/model.py                 logistic regression + random forest
src/run_all.py               runs everything in order
notebooks/exploration.ipynb  first look at the data
images/                      saved charts
```

## How to run

```
pip install -r requirements.txt
python src/run_all.py
```

or one step at a time:

```
python src/clean_data.py
python src/eda.py
python src/model.py
```

## Next steps

- more features from the Ticket column
- tune the random forest
- maybe a small streamlit app for predictions
