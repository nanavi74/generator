import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# -----------------------------
# Generate Dataset
# -----------------------------
np.random.seed(42)

hours = np.arange(1, 21)

marks = 10 + (hours * 4.5) + np.random.randint(-5, 6, size=len(hours))

data = pd.DataFrame({
    "Hours": hours,
    "Marks": marks
})

# -----------------------------
# Train Model
# -----------------------------
X = data[["Hours"]]
y = data["Marks"]

model = LinearRegression()
model.fit(X, y)

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(
    page_title="Student Marks Predictor",
    page_icon="📚",
    layout="centered"
)

st.title("Student Marks Predictor")

st.write(
    """
    This application:

    Creates a dataset

    Trains a Machine Learning model

    Predicts student marks

    Runs completely in one file
    """
)

# Show Dataset
st.subheader("Generated Dataset")

st.dataframe(data)

# User Input
hours_input = st.slider(
    "Select Study Hours",
    min_value=1,
    max_value=20,
    value=5
)

# Prediction
if st.button("Predict Marks"):

    prediction = model.predict([[hours_input]])[0]

    st.success(
        f"Predicted Marks: {prediction:.2f}"
    )

    if prediction >= 80:
        st.balloons()
        st.success("Excellent Performance!")
    elif prediction >= 60:
        st.info("Good Performance!")
    else:
        st.warning("Need More Study Time!")

# Model Information
st.subheader("Model Details")

st.write("Coefficient:", model.coef_[0])
st.write("Intercept:", model.intercept_)

# Visualization
st.subheader("Dataset Visualization")

st.line_chart(data.set_index("Hours"))

st.subheader("Project Workflow")

st.code("""
Dataset Generation
        ↓
Model Training
        ↓
Prediction
        ↓
Visualization
        ↓
Streamlit Deployment
""")