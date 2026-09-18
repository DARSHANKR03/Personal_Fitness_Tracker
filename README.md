# Personal Fitness Tracker: Machine Learning-Based Calorie Prediction

## Executive Summary

Personal Fitness Tracker is an interactive Streamlit web application that estimates the number of kilocalories burned during an exercise session. The application accepts basic user and workout measurements, derives Body Mass Index (BMI), and uses a `RandomForestRegressor` trained on the included exercise dataset to generate a calorie-burn prediction.

The project combines data preparation, feature engineering, supervised machine learning, and an interactive user interface in one lightweight Python application. In addition to the prediction, the application displays the submitted parameters, similar records from the dataset, and percentile-style comparisons with other exercise observations.

The system is organized around five primary concerns:

1. user input collection
2. exercise-data preparation
3. BMI feature engineering and categorical encoding
4. calorie prediction with a regression model
5. interactive presentation of predictions and comparisons

This project is intended for learning, experimentation, and personal fitness analytics. Its predictions should be treated as estimates rather than medical or physiological measurements.

---

## Motivation and Problem Context

Calorie expenditure varies according to several factors, including age, gender, body composition, exercise duration, heart rate, and body temperature. A simple interactive tool can help demonstrate how these variables may be used together to estimate energy expenditure from historical observations.

Many beginner machine-learning projects stop after training a model in a notebook. Personal Fitness Tracker extends that workflow into a usable application where a user can:

- provide exercise-related measurements through sidebar controls
- view the exact parameters submitted to the model
- receive an estimated calorie-burn value
- inspect dataset records with similar predicted calorie values
- compare age, duration, heart rate, and body temperature against the available data

From a software-engineering perspective, the project demonstrates an end-to-end local analytics workflow:

- CSV files provide the source data
- Pandas joins and transforms the datasets
- BMI is calculated from height and weight
- gender is converted into a machine-learning-friendly representation
- a random forest regression model learns from historical examples
- Streamlit renders the result in a browser-based interface

---

## System Architecture

The application is implemented as a compact layered data-processing system.

### 1. Presentation and Input Layer

The Streamlit interface provides the user-facing experience. The sidebar collects:

- age
- BMI
- exercise duration
- heart rate
- body temperature
- gender

The application uses sliders for numeric values and a radio button for gender selection. The submitted values are converted into a one-row Pandas `DataFrame` for prediction.

### 2. Data Acquisition Layer

The application reads two local CSV files from the project root:

- `exercise.csv` contains user identifiers and exercise measurements
- `calories.csv` contains user identifiers and observed calorie values

The files are joined using `User_ID`, allowing the measurements and target values to be used as one training dataset.

### 3. Feature Engineering Layer

The following transformations are performed before training:

- BMI is calculated using weight in kilograms and height in meters
- BMI is rounded to two decimal places
- the `User_ID` column is removed after joining
- `Gender` is one-hot encoded with `Gender_male` as the resulting indicator
- the training and prediction columns are aligned before inference

The resulting model features are:

- `Age`
- `BMI`
- `Duration`
- `Heart_Rate`
- `Body_Temp`
- `Gender_male`

### 4. Machine Learning Layer

The application splits the prepared data into training and testing partitions using an 80/20 split with `random_state=1`. A `RandomForestRegressor` is then trained with:

- `n_estimators=1000`
- `max_features=3`
- `max_depth=6`

The current application trains the model when the Streamlit script runs. It does not save a serialized model to disk.

### 5. Analytics and Presentation Layer

After prediction, the application displays:

- the predicted kilocalories
- up to five similar exercise records within approximately 10 kilocalories of the prediction
- the percentage of dataset observations below the user’s age
- the percentage of observations with lower exercise duration
- the percentage of observations with lower exercise heart rate
- the percentage of observations with lower exercise body temperature

---

## Repository Structure

```text
Personal Fitness Tracker/
├── app.py                 # Streamlit application and model pipeline
├── calories.csv           # User IDs and observed calorie values
├── exercise.csv           # Exercise measurements and user attributes
├── fitness_tracker.ipynb  # Notebook used for exploration or development
├── README.md              # Project documentation
└── venv/                  # Local virtual environment; do not commit to source control
```

### Dataset Relationship

The datasets are connected through the `User_ID` column:

```text
exercise.csv                         calories.csv
--------------                       ------------
User_ID                              User_ID
Gender                               Calories
Age
Height
Weight
Duration
Heart_Rate
Body_Temp
```

The application performs an inner merge on `User_ID`, so only users present in both files are included in the modeling dataset.

---

## Key Features

### Interactive Fitness Inputs

Users can adjust their exercise details directly from the Streamlit sidebar. The controls provide bounded values suitable for a demonstration application:

- age from 10 to 100
- BMI from 15 to 40
- duration from 0 to 35 minutes
- heart rate from 60 to 130 beats per minute
- body temperature from 36 to 42 degrees Celsius
- male or female gender selection

### BMI-Aware Calorie Estimation

BMI is used as a model feature when training the regressor. For the historical records, BMI is calculated from height and weight using:

$$
BMI = \frac{Weight\ (kg)}{Height\ (m)^2}
$$

The prediction form accepts BMI directly, allowing the user to provide the value used for inference.

### Random Forest Regression

The application uses an ensemble of decision trees to estimate continuous calorie values. Random forest regression is suitable for this demonstration because it can model non-linear relationships between exercise measurements and calorie expenditure without requiring feature scaling.

### Similar-Result Exploration

After generating a prediction, the app filters the merged dataset for records whose observed calorie values are within approximately 10 kilocalories of the prediction. These records provide context for the estimate and help users inspect comparable exercise sessions.

### Dataset-Based Comparisons

The general-information section calculates simple comparisons against the available dataset. For example, it reports the percentage of records where the observed age is lower than the entered age.

These are descriptive comparisons only. They are not health assessments, fitness rankings, or clinical interpretations.

### Browser-Based User Interface

Streamlit provides the complete application interface without requiring a separate frontend framework or backend service. Once launched, the app can be opened in a local browser.

---

## Technical Implementation Notes

### Data Loading and Joining

At startup, the application reads both CSV files with Pandas:

```python
calories = pd.read_csv("calories.csv")
exercise = pd.read_csv("exercise.csv")
exercise_df = exercise.merge(calories, on="User_ID")
```

The identifier is removed after the merge because it is a lookup key rather than a meaningful exercise measurement.

### Train/Test Preparation

The merged data is divided into training and testing partitions. BMI is added to each partition, and only the modeling columns are retained. Gender is converted from text into a numeric indicator using one-hot encoding.

The test set is currently prepared but the application does not display a formal evaluation metric in the Streamlit interface. The imported `mean_squared_error` and `metrics` utilities can support future evaluation improvements.

### Prediction-Column Alignment

The form collects `Gender_male` directly, while the training data obtains the column from one-hot encoding. Before prediction, the input row is reindexed to match the exact training-column order. Missing columns are filled with zero values.

This alignment prevents feature-order mismatches between model training and inference.

### Similar-Record Sampling

The application selects records in a prediction window from `prediction - 10` to `prediction + 10` kilocalories and displays a sample of five rows. If the filtered range contains fewer than five records, the current implementation may raise a sampling error; this is a useful area for future hardening.

### Streamlit Rerun Behavior

Streamlit reruns the script when a widget value changes. As a result, the datasets are reloaded and the random forest is retrained for each interaction. This keeps the implementation simple, but caching or model persistence would improve responsiveness for larger datasets.

---

## Technology Stack

The project uses the following tools and libraries:

- Python 3.x
- Streamlit for the interactive web application
- Pandas for data loading, joining, and transformation
- NumPy for numerical operations
- scikit-learn for data splitting and random forest regression
- Matplotlib and Seaborn for future or notebook-based visualization
- Jupyter Notebook for exploratory development
- CSV files for local dataset storage

The current app does not require a database, API server, cloud credentials, or external service.

---

## Setup and Installation

### Requirements

Before running the project, install:

- Python 3.9 or newer recommended
- pip
- a terminal or VS Code
- a modern web browser

The application reads `calories.csv` and `exercise.csv` using relative paths, so it should be launched from the project root or updated to use a reliable absolute/project-relative path strategy.

### Create a Virtual Environment

On Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

If PowerShell blocks script activation, activate the environment through the VS Code Python interpreter selector or use the appropriate execution-policy configuration for your machine.

### Install Dependencies

Install the libraries required by `app.py`:

```bash
pip install streamlit pandas numpy scikit-learn matplotlib seaborn
```

The project currently does not include a `requirements.txt` file. Creating one is recommended for reproducible installation:

```text
streamlit
pandas
numpy
scikit-learn
matplotlib
seaborn
```

### Verify the Project Files

Confirm that the following files are in the same directory before starting the application:

- `app.py`
- `calories.csv`
- `exercise.csv`

---

## Running the Project

### Start the Streamlit Application

From the project root, run:

```bash
streamlit run app.py
```

Alternatively, the application can be started with:

```bash
python -m streamlit run app.py
```

Streamlit will display a local URL, normally similar to:

```text
http://localhost:8501
```

Open that address in a browser and adjust the sidebar controls to generate a prediction.

### Typical User Workflow

1. Launch the Streamlit application.
2. Enter or adjust age, BMI, duration, heart rate, body temperature, and gender.
3. Review the displayed parameter row.
4. Wait for the model prediction to complete.
5. Read the estimated kilocalorie value.
6. Inspect similar dataset records.
7. Review the descriptive comparisons in the general-information section.

### Run the Notebook

The repository also contains `fitness_tracker.ipynb`, which can be opened in VS Code or Jupyter for exploratory analysis. Notebook execution may require the same Python packages as the Streamlit app.

---

## Practical Data Flow

A typical execution cycle is as follows:

1. Streamlit renders the sidebar controls.
2. The user enters personal and exercise parameters.
3. The input values are converted into a one-row DataFrame.
4. `exercise.csv` and `calories.csv` are loaded.
5. Both files are merged using `User_ID`.
6. BMI is calculated for historical exercise records.
7. The data is split into training and testing partitions.
8. Gender is one-hot encoded.
9. A random forest regression model is trained.
10. The user input is aligned to the model feature columns.
11. The model predicts calorie expenditure.
12. Similar results and dataset comparisons are displayed.

This creates a complete local workflow from raw tabular data to an interactive machine-learning result.

---

## Input and Output Reference

### User Inputs

| Input | Meaning | Used as |
|---|---|---|
| Age | User age in years | Model feature and comparison |
| BMI | Body Mass Index | Model feature |
| Duration | Exercise duration in minutes | Model feature and comparison |
| Heart Rate | Heart rate during exercise | Model feature and comparison |
| Body Temperature | Temperature in degrees Celsius | Model feature and comparison |
| Gender | Selected gender category | Encoded as `Gender_male` |

### Application Outputs

| Output | Description |
|---|---|
| Your Parameters | The feature row submitted for prediction |
| Prediction | Estimated kilocalories burned |
| Similar Results | Historical rows near the predicted calorie value |
| General Information | Percentage-based comparisons with dataset observations |

---

## Model Configuration

The current model is configured as follows:

| Parameter | Value |
|---|---:|
| Estimator | `RandomForestRegressor` |
| Number of trees | `1000` |
| Maximum features | `3` |
| Maximum depth | `6` |
| Test size | `20%` |
| Split random state | `1` |

These values are demonstration settings, not a guaranteed optimal configuration. Model quality should be assessed with appropriate validation and domain knowledge before relying on the output.

---

## Limitations and Design Caveats

This project is an educational prototype rather than a clinically validated calorie calculator.

Important considerations include:

- the model learns only from the supplied CSV records
- predictions depend on the quality, coverage, and representativeness of the dataset
- the data may not represent all ages, body types, exercise intensities, or fitness levels
- the application does not show validation metrics such as MAE, RMSE, or $R^2$
- the model is retrained on every Streamlit rerun
- no trained model artifact is saved for reproducible deployment
- the input ranges are manually bounded for demonstration purposes
- BMI is supplied by the user in the interface and is not recalculated from entered height and weight
- similar-result sampling may fail when fewer than five records match the prediction range
- file paths are relative to the working directory
- the predictions should not be used for medical, nutritional, or treatment decisions

Calorie expenditure is affected by factors that may not be represented in the dataset, including exercise type, fitness level, metabolic rate, wearable-device accuracy, environmental conditions, and measurement error.

---

## Suggested Future Enhancements

The project can be extended in several useful directions:

### Data and Validation Improvements

- add explicit MAE, RMSE, and $R^2$ evaluation output
- use cross-validation for more reliable model assessment
- inspect missing values and duplicate records
- add data-quality validation when CSV files are loaded
- document the dataset source and collection methodology

### Model Improvements

- compare random forest with linear regression, gradient boosting, and other regressors
- tune hyperparameters with cross-validation
- save and load the trained model with `joblib`
- add feature-importance visualizations
- monitor prediction uncertainty or error ranges

### Application Improvements

- calculate BMI from height and weight fields instead of asking for BMI directly
- replace fixed ranges with configurable or data-informed limits
- handle fewer than five similar records safely
- cache datasets and the trained model with Streamlit caching
- add charts for exercise duration, heart rate, BMI, and calories
- add a reset button and clearer validation messages
- improve accessibility and responsive layout

### Reproducibility and Deployment

- add a `requirements.txt` file
- add automated tests for data preparation and prediction input alignment
- add a `.gitignore` that excludes `venv/`, caches, and generated artifacts
- package the application for Docker or cloud deployment
- provide a sample configuration and deployment guide

---

## Quick Start

```bash
python -m venv venv
```

Activate the environment, install the required Python packages, and then run:

```bash
python -m streamlit run app.py
```

Keep `app.py`, `calories.csv`, and `exercise.csv` in the same project directory. Open the local Streamlit URL, enter exercise details, and review the predicted calorie value.

---

## Responsible Use Disclaimer

This repository is provided for educational, personal-project, and demonstration purposes. The estimated calorie values are generated by a machine-learning model trained on a limited dataset and should not be interpreted as exact physiological measurements.

Do not use this application as a substitute for advice from a qualified healthcare, fitness, or nutrition professional. Users should make health and exercise decisions using appropriate professional guidance and validated measurement tools.

---

## Summary

Personal Fitness Tracker demonstrates how a small Python project can combine tabular data, feature engineering, machine learning, and an interactive web interface. It provides a practical example of:

- joining related CSV datasets
- deriving BMI as a predictive feature
- encoding categorical data
- training a random forest regression model
- generating predictions from interactive inputs
- presenting similar observations and descriptive comparisons

The project is especially suitable for students and developers learning Python data science, scikit-learn regression, and Streamlit application development.

---

## Additional Project Links

- [Application source](app.py)
- [Calories dataset](calories.csv)
- [Exercise dataset](exercise.csv)
- [Exploratory notebook](fitness_tracker.ipynb)
