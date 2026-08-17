"""
Streamlit app for ML Assignment 2 - Income Classification.

The models were already trained in model/train_models.ipynb and saved as .pkl files.
This app just loads them, scores an uploaded test file, and shows the results.

To run:  streamlit run app.py
"""

import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
                             recall_score, f1_score, matthews_corrcoef,
                             confusion_matrix, classification_report)

MODEL_NAMES = ["Logistic Regression", "Decision Tree", "kNN",
               "Naive Bayes", "Random Forest"]


@st.cache_resource   # so the .pkl file is read from disk only once
def load_model(name):
    filename = name.lower().replace(" ", "_") + ".pkl"
    return joblib.load("model/" + filename)


st.set_page_config(page_title="Income Prediction", layout="wide")

st.title("Who earns more than $50K?")
st.write("""
This app compares five classification models trained on the UCI Adult (Census Income)
dataset. Upload the test file, pick a model, and see how well that model does.
""")

# The metrics I calculated in the notebook, so all five models can be compared at once.
# This goes in the main area rather than the sidebar because six columns do not fit in
# the sidebar's width - most of the table ends up hidden behind a scrollbar.
with open("model/metrics.json") as f:
    saved_metrics = json.load(f)

st.header("All five models compared")
st.dataframe(pd.DataFrame(saved_metrics).T, use_container_width=True)
st.caption(
    "Measured on the 9,045 rows held out from training. Random Forest is the best model "
    "on this dataset - it wins on five of the six metrics."
)

st.divider()

# --- Step 1: the user uploads the test data ---
uploaded_file = st.file_uploader("Upload test_data.csv", type="csv")

# --- Step 2: the user picks which model to use ---
chosen_model = st.selectbox("Pick a model", MODEL_NAMES)

if uploaded_file is None:
    st.info("Upload test_data.csv (it is in the GitHub repo) to see the results.")
    st.stop()

test_df = pd.read_csv(uploaded_file)

# The models were trained on a fixed set of columns and on income labels written
# exactly as "<=50K" and ">50K", so I check both before scoring anything. Without
# these checks a slightly different file either crashes the page or, worse, shows
# confident looking metrics that are meaningless.
if "income" not in test_df.columns:
    st.error("The uploaded file needs an 'income' column with the true answers.")
    st.stop()

expected_columns = list(load_model(chosen_model).feature_names_in_)
missing = [col for col in expected_columns if col not in test_df.columns]
if missing:
    st.error(f"These columns are missing from the file: {', '.join(missing)}")
    st.info("Upload test_data.csv from the repository, which has all 14 features.")
    st.stop()

labels_found = set(test_df["income"].unique())
if not labels_found <= {"<=50K", ">50K"}:
    st.error(
        "The income column should only contain '<=50K' or '>50K'. "
        f"This file has: {', '.join(str(v) for v in sorted(labels_found))}"
    )
    st.stop()

st.success(f"Loaded {len(test_df)} rows.")
if st.checkbox("Show the uploaded data"):
    st.dataframe(test_df.head(10))

X_test = test_df.drop(columns=["income"])
y_test = (test_df["income"] == ">50K").astype(int)

model = load_model(chosen_model)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# --- Step 3: show the six evaluation metrics ---
st.header(f"Results for {chosen_model}")

# AUC compares high earners against low earners, so it needs both to be present.
both_classes = y_test.nunique() == 2
if not both_classes:
    st.warning(
        "This file only contains one of the two classes, so AUC cannot be calculated. "
        "The other five metrics are still shown."
    )

scores = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "AUC": roc_auc_score(y_test, y_prob) if both_classes else None,
    "Precision": precision_score(y_test, y_pred, zero_division=0),
    "Recall": recall_score(y_test, y_pred, zero_division=0),
    "F1": f1_score(y_test, y_pred, zero_division=0),
    "MCC": matthews_corrcoef(y_test, y_pred),
}

columns = st.columns(6)
for column, (metric_name, value) in zip(columns, scores.items()):
    column.metric(metric_name, "n/a" if value is None else round(value, 4))

# --- Step 4: confusion matrix and classification report ---
left, right = st.columns(2)

with left:
    st.subheader("Confusion matrix")
    # labels=[0, 1] forces a 2x2 matrix even if the file only has one class,
    # otherwise the diagonal below would go out of bounds
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    figure, axis = plt.subplots(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["<=50K", ">50K"],
                yticklabels=["<=50K", ">50K"], ax=axis)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    st.pyplot(figure)
    plt.close(figure)      # Streamlit reruns this script on every click

    st.caption(f"Correct predictions: {cm[0][0] + cm[1][1]} out of {len(y_test)}")

with right:
    st.subheader("Classification report")
    report = classification_report(y_test, y_pred,
                                   target_names=["<=50K", ">50K"],
                                   output_dict=True)
    st.dataframe(pd.DataFrame(report).T.round(3))
