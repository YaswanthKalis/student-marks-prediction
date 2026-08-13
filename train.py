import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. Load dataset
df = pd.read_csv("dataset/Exam_Score_Prediction.csv")

# 2. Select features
X = df[
    [
        "age",
        "gender",
        "course",
        "study_hours",
        "class_attendance",
        "internet_access",
        "sleep_hours",
        "sleep_quality",
        "study_method",
        "facility_rating",
        "exam_difficulty"
    ]
]

# 3. Target
y = df["exam_score"]


# 4. Separate numerical and categorical columns

numerical_features = [
    "age",
    "study_hours",
    "class_attendance",
    "sleep_hours"
]

categorical_features = [
    "gender",
    "course",
    "internet_access",
    "sleep_quality",
    "study_method",
    "facility_rating",
    "exam_difficulty"
]


# 5. Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)


# 6. Create ML pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ]
)


# 7. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# 8. Train model
model.fit(X_train, y_train)


# 9. Make predictions
y_pred = model.predict(X_test)


# 10. Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)


print("\n----- MODEL RESULTS -----")
print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# Save trained model
joblib.dump(model, "model/student_marks_model.pkl")

print("Model saved successfully!")