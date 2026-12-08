from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_FILE = Path(__file__).resolve().parent / "data_banknote_authentication.csv"
FEATURES = ["variance", "skewness", "curtosis", "entropy"]
LABELS = {0: "Likely genuine", 1: "Likely forged"}

st.set_page_config(
    page_title="Banknote Authentication", page_icon="💵", layout="centered"
)


@st.cache_data
def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_FILE.name}. Keep the CSV next to app.py."
        )
    return pd.read_csv(DATA_FILE, header=None, names=FEATURES + ["target"])


@st.cache_resource
def train_model():
    data = load_data()
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES],
        data["target"],
        test_size=0.2,
        random_state=42,
        stratify=data["target"],
    )
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3))
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    return (
        model,
        accuracy_score(y_test, predictions),
        confusion_matrix(y_test, predictions),
    )


st.title("💵 Banknote Authentication")
st.write(
    "Enter the four image measurements below. A K-nearest neighbors model will "
    "estimate whether the note resembles genuine or forged examples in the dataset."
)
st.info(
    "This is a classroom machine-learning demo. It cannot verify a real banknote "
    "and should not be used for financial decisions."
)

try:
    data = load_data()
    model, test_accuracy, matrix = train_model()
except Exception as exc:
    st.error(f"The app could not load or train the model: {exc}")
    st.stop()

with st.form("banknote_features"):
    st.subheader("Banknote features")
    columns = st.columns(2)
    values = {}
    for i, feature in enumerate(FEATURES):
        values[feature] = columns[i % 2].number_input(
            feature.capitalize(),
            min_value=float(data[feature].min()),
            max_value=float(data[feature].max()),
            value=float(data[feature].median()),
            help=f"Observed range: {data[feature].min():.3f} to {data[feature].max():.3f}",
        )
    submitted = st.form_submit_button("Classify banknote", type="primary")

if submitted:
    sample = pd.DataFrame([values], columns=FEATURES)
    prediction = int(model.predict(sample)[0])
    message = f"Prediction: {LABELS[prediction]}"
    if prediction == 0:
        st.success(message)
    else:
        st.warning(message)
    st.caption(
        "Predictions are estimates from the training dataset, not proof of authenticity."
    )

with st.expander("About this model"):
    st.write("The app uses the same four features and a 3-neighbor KNN classifier.")
    st.metric("Held-out test accuracy", f"{test_accuracy:.1%}")
    st.write("Confusion matrix (rows: actual class 0/1; columns: predicted class 0/1)")
    st.dataframe(
        pd.DataFrame(
            matrix,
            index=["Actual 0", "Actual 1"],
            columns=["Predicted 0", "Predicted 1"],
        )
    )
    st.caption("Class 0 = genuine; class 1 = forged.")
