# Movie Rating Classifier: Decision Tree vs. KNN

Classifies movies into **low**, **medium** or **high** audience rating from their metadata, and compares two classic machine learning models.

## Data

[The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) on Kaggle (`movies_metadata.csv`).

## Pipeline

1. **Cleaning:** remove duplicates, convert numeric columns, fill missing values, keep films with budget or revenue data.
2. **Target:** turn `vote_average` into three classes: low (< 5), medium (5 to 7), high (≥ 7).
3. **Features:** budget, revenue, runtime, vote count, popularity, scaled with `StandardScaler`.
4. **Split:** 80/20 stratified train/test split.
5. **Models:** `DecisionTreeClassifier` (max depth 10) and `KNeighborsClassifier` (k = 5).
6. **Evaluation:** accuracy, precision, recall, F1 score, confusion matrix and classification report.

## Run

```bash
pip install -r requirements.txt
# put movies_metadata.csv in this folder
python movie_rating_classifier.py
```

`movie_rating_classifier.ipynb` and `kaggle_notebook.py` are the notebook versions used on Kaggle.

## Tools

Python · pandas · NumPy · scikit-learn
