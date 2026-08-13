import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("model/student_marks_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Student Exam Score Predictor",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Exam Score Predictor")
st.write("Enter student details to predict the expected exam score.")

st.divider()

# Student inputs
age = st.number_input(
    "Age",
    min_value=15,
    max_value=30,
    value=20
)

gender = st.selectbox(
    "Gender",
    ["male", "female", "other"]
)

course = st.selectbox(
    "Course",
    ["diploma", "bca", "b.sc", "other"]
)

study_hours = st.number_input(
    "Study Hours",
    min_value=0.0,
    max_value=24.0,
    value=5.0
)

class_attendance = st.number_input(
    "Class Attendance (%)",
    min_value=0.0,
    max_value=100.0,
    value=75.0
)

internet_access = st.selectbox(
    "Internet Access",
    ["yes", "no"]
)

sleep_hours = st.number_input(
    "Sleep Hours",
    min_value=0.0,
    max_value=24.0,
    value=7.0
)

sleep_quality = st.selectbox(
    "Sleep Quality",
    ["low", "medium", "high"]
)

study_method = st.selectbox(
    "Study Method",
    ["coaching", "online videos", "self-study", "group study"]
)

facility_rating = st.selectbox(
    "Facility Rating",
    ["low", "medium", "high"]
)

exam_difficulty = st.selectbox(
    "Exam Difficulty",
    ["easy", "moderate", "hard"]
)


# Prediction
if st.button("🔮 Predict Exam Score", use_container_width=True):

    input_data = pd.DataFrame({
        "age": [age],
        "gender": [gender],
        "course": [course],
        "study_hours": [study_hours],
        "class_attendance": [class_attendance],
        "internet_access": [internet_access],
        "sleep_hours": [sleep_hours],
        "sleep_quality": [sleep_quality],
        "study_method": [study_method],
        "facility_rating": [facility_rating],
        "exam_difficulty": [exam_difficulty]
    })

    prediction = model.predict(input_data)[0]

    # Keep prediction between 0 and 100
    prediction = max(0, min(100, prediction))

    st.divider()

    st.success(f"### Predicted Exam Score: {prediction:.2f} / 100")

    if prediction >= 75:
        st.write("🎉 Excellent expected performance!")
    elif prediction >= 50:
        st.write("👍 Expected performance is moderate.")
    else:
        st.write("📚 More preparation may be helpful.")