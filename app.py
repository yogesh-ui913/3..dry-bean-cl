import os
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Dry Bean Classification",
    page_icon="🌱"
)

st.title("🌱 Dry Bean Classification App")

PIPELINE_FILE = 'svm_bean_pipeline.joblib'

if not os.path.exists(PIPELINE_FILE):
    st.error(f"Pipeline file '{PIPELINE_FILE}' not found. Run the training script to generate it.")
    st.stop()

try:
    pipeline = joblib.load(PIPELINE_FILE)
    model = pipeline['model']
    scaler = pipeline['scaler']
    le = pipeline.get('le')
except Exception as e:
    st.error(f"Failed to load pipeline from '{PIPELINE_FILE}': {e}")
    st.stop()

if scaler is None:
    st.error(f"Scaler not found inside '{PIPELINE_FILE}'. Prediction requires the scaler used during training.")
    st.stop()

st.write("Enter bean measurements below:")

Area = st.number_input("Area", value=0.0)
Perimeter = st.number_input("Perimeter", value=0.0)
MajorAxisLength = st.number_input("MajorAxisLength", value=0.0)
MinorAxisLength = st.number_input("MinorAxisLength", value=0.0)
AspectRation = st.number_input("AspectRation", value=0.0)
Eccentricity = st.number_input("Eccentricity", value=0.0)
ConvexArea = st.number_input("ConvexArea", value=0.0)
EquivDiameter = st.number_input("EquivDiameter", value=0.0)
Extent = st.number_input("Extent", value=0.0)
roundness = st.number_input("roundness", value=0.0)
Compactness = st.number_input("Compactness", value=0.0)
ShapeFactor1 = st.number_input("ShapeFactor1", value=0.0)
ShapeFactor2 = st.number_input("ShapeFactor2", value=0.0)
ShapeFactor3 = st.number_input("ShapeFactor3", value=0.0)

if st.button("Predict"):
    data = pd.DataFrame({
        "Area": [Area],
        "Perimeter": [Perimeter],
        "MajorAxisLength": [MajorAxisLength],
        "MinorAxisLength": [MinorAxisLength],
        "AspectRation": [AspectRation],
        "Eccentricity": [Eccentricity],
        "ConvexArea": [ConvexArea],
        "EquivDiameter": [EquivDiameter],
        "Extent": [Extent],
        "roundness": [roundness],
        "Compactness": [Compactness],
        "ShapeFactor1": [ShapeFactor1],
        "ShapeFactor2": [ShapeFactor2],
        "ShapeFactor3": [ShapeFactor3]
    })

    try:
        scaled_data = scaler.transform(data)
    except Exception as e:
        st.error(f"Error scaling input: {e}")
        st.stop()

    try:
        prediction = model.predict(scaled_data)
    except Exception as e:
        st.error(f"Error predicting with model: {e}")
        st.stop()

    if le is not None:
        try:
            predicted_label = le.inverse_transform(prediction.astype(int))[0]
        except Exception:
            predicted_label = str(prediction[0])
    else:
        predicted_label = str(prediction[0])

    st.success(f"Predicted Bean Class: {predicted_label}")