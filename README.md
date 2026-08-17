# Income Classification - ML Assignment 2

Machine Learning (AIMLCZG565) | M.Tech AIML | BITS Pilani WILP

Five classification models trained on the UCI Adult (Census Income) dataset, compared
using six evaluation metrics, with a Streamlit app to try them out.

---

## a. Problem statement

Given the census details of a person - age, education, occupation, marital status, hours
worked per week and so on - predict whether that person earns **more than $50,000 a year**.

This is a **binary classification** problem with two classes: `>50K` and `<=50K`.

It is a useful problem because the same pattern (predict a yes/no outcome from a mix of
numbers and categories) shows up in credit scoring, churn prediction and medical
diagnosis.

## b. Dataset description

| | |
|---|---|
| Name | Adult / Census Income |
| Source | UCI Machine Learning Repository (loaded through OpenML) |
| Instances | 48,842 total, 45,222 after removing rows with missing values |
| Features | 14 |
| Target | `income` - `>50K` or `<=50K` |
| Type | Binary classification |

**The 14 features:**

- **6 numeric:** `age`, `fnlwgt`, `education-num`, `capital-gain`, `capital-loss`,
  `hours-per-week`
- **8 categorical:** `workclass`, `education`, `marital-status`, `occupation`,
  `relationship`, `race`, `sex`, `native-country`

**Class balance:** about 25% of people earn `>50K` and 75% earn `<=50K`. The dataset is
imbalanced, which is why I did not rely on accuracy alone - a model that predicts
`<=50K` for everybody and never thinks at all would already score 75%. AUC, F1 and MCC
give a fairer picture.

**Missing values:** some cells contain `?`. I dropped those rows, which left 45,222.

**How I prepared the data:**

1. Numeric columns scaled with `StandardScaler`. This matters most for kNN, which
   measures distances between points - without scaling, a large column like `fnlwgt`
   would drown out everything else.
2. Categorical columns converted with `OneHotEncoder`, since sklearn cannot handle text.
3. Both steps combined in a `ColumnTransformer` and attached to every model using a
   `Pipeline`. This way the saved model file already knows how to encode raw data, so the
   Streamlit app can accept a plain CSV without repeating any of the preparation.
4. Split 80% training / 20% test with `stratify=y`, so both sets keep the same class
   balance. The test set (9,045 rows) is saved as `test_data.csv`.

## c. GitHub repository link

https://github.com/bimalkpanigrahi/adult-income-prediction

**Live Streamlit app:** https://2025ac05051-adult-income-prediction-final.streamlit.app/

## d. Models used

All five models were trained on the same training set and tested on the same 9,045 test
rows, so the numbers below are directly comparable.

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---------------|----------|--------|-----------|--------|--------|--------|
| Logistic Regression | 0.8460 | 0.9047 | 0.7316 | 0.5981 | 0.6582 | 0.5648 |
| Decision Tree | 0.8067 | 0.7485 | 0.6054 | 0.6329 | 0.6188 | 0.4897 |
| kNN | 0.8336 | 0.8831 | 0.6904 | 0.5959 | 0.6397 | 0.5347 |
| Naive Bayes | 0.6448 | 0.8507 | 0.4046 | **0.9188** | 0.5618 | 0.4120 |
| Random Forest (Ensemble) | **0.8582** | **0.9144** | **0.7856** | 0.5883 | **0.6728** | **0.5946** |

### Observations on model performance

| ML Model Name | Observation about model performance |
|---------------|-------------------------------------|
| Logistic Regression | Did surprisingly well for such a simple model - second best on almost every metric, just behind Random Forest (AUC 0.905 against 0.914). It is a bit cautious: precision is high (0.73) but recall is only 0.60, so it misses about 40% of the actual high earners. Being a linear model it can only draw one straight boundary, so it cannot capture rules like "high education AND many hours together mean something extra". |
| Decision Tree | The worst at ranking - it has the lowest AUC of all five (0.749). I did not set a maximum depth, so the tree kept splitting until it had memorised the training data - the classic overfitting problem. Its accuracy of 0.807 still looks acceptable, which is a good reminder that accuracy alone can hide a weak model. |
| kNN | Middle of the pack (accuracy 0.834, AUC 0.883). It works, but one-hot encoding turns 14 columns into around a hundred, and in that many dimensions every point starts to look equally far from every other point, so the neighbours are less informative than they would be on fewer features. I used k=15 to reduce this noise. |
| Naive Bayes | The odd one out. It found 92% of the high earners - the best recall of all five - but only 40% of the people it flagged actually earned `>50K`, and its accuracy (0.645) was the lowest. The cause is its core assumption that all features are independent. Here they clearly are not: education, occupation and hours worked all move together, so the model counts the same evidence several times and predicts `>50K` far too often. |
| Random Forest (Ensemble) | **The best model.** It won on five of the six metrics. It builds many decision trees, each on a different random sample of rows and features, then lets them vote. Because the trees make different mistakes, the mistakes cancel out in the vote - which is exactly the weakness of the single Decision Tree above being fixed. |
| **Overall winner for your dataset?** | **Random Forest** - best on accuracy (0.858), AUC (0.914), precision (0.786), F1 (0.673) and MCC (0.595). What I take from the full table is that Logistic Regression came a very close second even though it can only draw a straight boundary, so the split between the two income groups is mostly linear, and the Random Forest is winning on the leftover interactions between features. |

### Where each model goes wrong

![Confusion matrices for all five models](confusion_matrices.png)

The two off-diagonal boxes are the interesting ones: bottom-left is high earners the model
missed, top-right is people it wrongly flagged. Naive Bayes is the obvious outlier - it misses
only 182 high earners, the fewest of any model, but wrongly flags 3,031 people to do it.
Random Forest is the mirror image, with the fewest false alarms (360) but 923 missed.

The last panel shows the ROC curves, which measure something different: how well each model
*ranks* people, before any cut-off is applied. This is where Naive Bayes redeems itself - worst
accuracy of the five, but its curve still sits well above the diagonal at 0.851 AUC, so it can
tell the two groups apart and is simply drawing its line in the wrong place. The Decision Tree
shows the opposite problem: its curve is a coarse zig-zag rather than a smooth arc, because a
tree only produces a few distinct probability values, so there is very little to rank with.
That is why it has the lowest AUC (0.749) even though its accuracy beats Naive Bayes.

### One experiment I ran: does balancing the classes help?

Because only 24% of people earn `>50K`, every model leans towards the majority class - Random
Forest misses 923 of the 2,242 high earners. So I tried re-training with
`class_weight='balanced'`, which makes each `>50K` row count about three times more.

| Random Forest setting | Accuracy | AUC | Precision | Recall | F1 | MCC |
|-----------------------|----------|--------|-----------|--------|--------|--------|
| default (what I submitted) | 0.8582 | 0.9144 | 0.7856 | 0.5883 | 0.6728 | 0.5946 |
| `class_weight='balanced'` | 0.8205 | 0.9115 | 0.5986 | 0.8368 | 0.6979 | 0.5915 |

Recall jumped from 0.588 to 0.837, but precision fell from 0.786 to 0.599.

I decided not to keep it, because AUC stayed flat (0.9144 to 0.9115) and MCC got slightly
worse. Those two do not reward guessing the majority class, so if the model had really
improved they should have gone up. Instead the weighting just moves the cut-off point,
trading precision for recall.

## Repository structure

```
.
|-- app.py                 Streamlit app
|-- requirements.txt       libraries needed to run it
|-- README.md              this file
|-- test_data.csv          the 20% test split, used in the app
|-- confusion_matrices.png the plot the notebook produces
`-- model/
    |-- train_models.ipynb notebook that trains and saves all five models
    |-- adult_raw.csv      the raw dataset, so the notebook runs without internet
    |-- metrics.json       the metrics table, so the app can show it
    |-- logistic_regression.pkl
    |-- decision_tree.pkl
    |-- knn.pkl
    |-- naive_bayes.pkl
    `-- random_forest.pkl
```

## How to run this

```bash
pip install -r requirements.txt
streamlit run app.py
```

Run it from the project folder, since the app looks for the models in `model/`.

To train the models again, open `model/train_models.ipynb` in Jupyter and run all cells.
It rewrites the `.pkl` files, `metrics.json` and `test_data.csv`.

## What the Streamlit app does

1. **See all five models compared** - the full metrics table is shown as soon as the page
   opens, before anything is uploaded.
2. **Upload a CSV** - only the test data is uploaded, as the assignment asks.
3. **Pick a model** from the dropdown - all five are available.
4. **See the six metrics** for the model you picked, calculated live on the file you
   uploaded.
5. **See the confusion matrix and the classification report** for that model.

## Deployment

The app is deployed on Streamlit Community Cloud, running Python 3.12. `requirements.txt`
pins `scikit-learn==1.6.1` because a saved `.pkl` file can only be opened by the same
version of scikit-learn that created it.
