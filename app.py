import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics
import joblib
from pathlib import Path

import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Personal Fitness Tracker",
    page_icon=":runner:",
    layout="wide",
)

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] > .main {
        min-height: 100vh;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 0.5rem;
        max-width: 96%;
    }
    [data-testid="stSidebar"] {
        min-width: 250px;
        max-width: 250px;
        overflow-y: auto;
    }
    h1, h2, h3 {
        line-height: 1.25 !important;
        margin-top: 0.25rem !important;
        margin-bottom: 0.25rem !important;
    }
    [data-testid="stMarkdownContainer"] p {
        margin-bottom: 0.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Personal Fitness Tracker")
st.write("In this WebApp you will be able to observe your predicted calories burned in your body. Pass your parameters such as `Age`, `Gender`, `BMI`, etc., into this WebApp and then you will see the predicted value of kilocalories burned.")

st.sidebar.header("User Input Parameters: ")

def user_input_features():
    age = st.sidebar.slider("Age: ", 10, 100, 30)
    bmi = st.sidebar.slider("BMI: ", 15, 40, 20)
    duration = st.sidebar.slider("Duration (min): ", 0, 35, 15)
    heart_rate = st.sidebar.slider("Heart Rate: ", 60, 130, 80)
    body_temp = st.sidebar.slider("Body Temperature (C): ", 36, 42, 38)
    gender_button = st.sidebar.radio("Gender: ", ("Male", "Female"))

    gender = 1 if gender_button == "Male" else 0

    # Use column names to match the training data
    data_model = {
        "Age": age,
        "BMI": bmi,
        "Duration": duration,
        "Heart_Rate": heart_rate,
        "Body_Temp": body_temp,
        "Gender_male": gender  # Gender is encoded as 1 for male, 0 for female
    }

    features = pd.DataFrame(data_model, index=[0])
    return features

df = user_input_features()

# Load and preprocess data
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "random_forest_calories_model.pkl"

calories = pd.read_csv(BASE_DIR / "calories.csv")
exercise = pd.read_csv(BASE_DIR / "exercise.csv")

exercise_df = exercise.merge(calories, on="User_ID")
exercise_df.drop(columns="User_ID", inplace=True)

@st.cache_resource
def load_saved_model():
    try:
        return joblib.load(MODEL_PATH)
    except (TypeError, ValueError, EOFError):
        return None


random_reg = load_saved_model()

if random_reg is None:
    exercise_train_data, exercise_test_data = train_test_split(
        exercise_df,
        test_size=0.2,
        random_state=1,
    )

    for data in [exercise_train_data, exercise_test_data]:
        data["BMI"] = data["Weight"] / ((data["Height"] / 100) ** 2)
        data["BMI"] = data["BMI"].round(2)

    training_columns = [
        "Gender",
        "Age",
        "BMI",
        "Duration",
        "Heart_Rate",
        "Body_Temp",
        "Calories",
    ]
    exercise_train_data = pd.get_dummies(
        exercise_train_data[training_columns],
        drop_first=True,
    )

    X_train = exercise_train_data.drop("Calories", axis=1)
    y_train = exercise_train_data["Calories"]

    random_reg = RandomForestRegressor(
        n_estimators=1000,
        max_features=3,
        max_depth=6,
    )
    random_reg.fit(X_train, y_train)
    joblib.dump(random_reg, MODEL_PATH)

feature_columns = list(random_reg.feature_names_in_)

# Align prediction data columns with the model's training columns
df = df.reindex(columns=feature_columns, fill_value=0)

# Make prediction
prediction = random_reg.predict(df)

# Find similar results based on predicted calories
calorie_range = [prediction[0] - 10, prediction[0] + 10]
similar_data = exercise_df[(exercise_df["Calories"] >= calorie_range[0]) & (exercise_df["Calories"] <= calorie_range[1])]

# Boolean logic for age, duration, etc., compared to the user's input
boolean_age = (exercise_df["Age"] < df["Age"].values[0]).tolist()
boolean_duration = (exercise_df["Duration"] < df["Duration"].values[0]).tolist()
boolean_body_temp = (exercise_df["Body_Temp"] < df["Body_Temp"].values[0]).tolist()
boolean_heart_rate = (exercise_df["Heart_Rate"] < df["Heart_Rate"].values[0]).tolist()

age_percent = round(sum(boolean_age) / len(boolean_age) * 100)
duration_percent = round(sum(boolean_duration) / len(boolean_duration) * 100)
heart_rate_percent = round(sum(boolean_heart_rate) / len(boolean_heart_rate) * 100)
body_temp_percent = round(sum(boolean_body_temp) / len(boolean_body_temp) * 100)

top_left, top_center, top_right = st.columns([1.15, 0.75, 1.1], gap="medium")

with top_left:
    st.subheader("Your Parameters")
    st.dataframe(df, width="stretch", hide_index=True, height=75)

with top_center:
    st.subheader("Prediction")
    st.metric("Estimated calories", f"{round(prediction[0], 2)} kcal")

with top_right:
    st.subheader("General Information")
    st.write(f"Older than **{age_percent}%** of people")
    st.write(f"Longer duration than **{duration_percent}%** of people")
    st.write(f"Higher heart rate than **{heart_rate_percent}%** of people")
    st.write(f"Higher body temperature than **{body_temp_percent}%** of people")

st.subheader("Similar Results")
if len(similar_data) > 0:
    st.dataframe(
        similar_data.sample(min(5, len(similar_data))),
        width="stretch",
        hide_index=True,
        height=238,
    )
else:
    st.info("No closely matching exercise records found.")
