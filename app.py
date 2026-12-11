#import functions/Libraries
import joblib
import pandas as pd
import streamlit as st

FEATURES = [
    "Clump Thickness",
    "Uniformity of Cell Size",
    "Uniformity of Cell Shape",
    "Marginal Adhesion",
    "Single Epithelial Cell Size",
    "Bare Nuclei",
    "Bland Chromatin",
    "Normal Nucleoli",
    "Mitoses",
]

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


st.title("Breast Cancer Prediction")
st.write("Predicts Benign or Malignant from nine cell features scored from 1 to 10.")
st.caption("Educational use only and not for clinical diagnosis.")

inputs = {}
for feature in FEATURES:
    inputs[feature] = st.slider(feature, min_value=1, max_value=10, value=5, step=1)

#AI helped me make the predict button and result from prediction
if st.button("Predict"):
    model = load_model()
    data = pd.DataFrame([[inputs[f] for f in FEATURES]], columns=FEATURES)
    pred = model.predict(data)[0]

    if str(pred).lower() in ("benign", "0", "2"):
        label = "Benign"
    else:
        label = "Malignant"

    st.write(f"Prediction: {label}")