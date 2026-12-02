# Student Performance Prediction (SPP)

## 1. Project Overview

The Student Performance Prediction (SPP) project is an AI-based application designed to help teachers and academic advisors understand student performance and identify unusual patterns in student data.

The system provides two main outputs:

- **Exam Score Prediction:** Predicts a student's expected exam score using a Regression model.
- **Anomaly Detection:** Identifies unusual patterns in student information using an Anomaly Detection model.

The project includes an interactive Streamlit application that allows users to enter student information and view the prediction results.

## 2. Dataset

The project uses the **Student Performance Factors** dataset, available on Kaggle.

Dataset source:  
https://www.kaggle.com/datasets/lainguyn123/student-performance-factors

The dataset contains student-related information, including study habits, attendance, sleep hours, previous scores, and family background.

The target variable is `Exam_Score`.

## 3. Main Features

- Data loading and validation.
- Handling missing values and invalid records.
- Exploratory Data Analysis (EDA).
- Data visualization.
- Data transformation and preprocessing.
- Regression-based exam score prediction.
- Anomaly detection.
- Model evaluation and comparison.
- Interactive Streamlit application.
- Automated testing using pytest.

## 4. Technologies and Requirements

The project uses Python and the following libraries:

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- streamlit
- joblib
- pytest

All required libraries are listed in `requirements.txt`.

## 5. Project Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/areenalobaid-8800/ARTI303-Group-Project.git
cd ARTI303-Group-Project
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**macOS / Linux:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Project Configuration

The project uses `config.py` to define configuration settings, including:

- Dataset paths.
- Model and output directories.
- Target column.
- Test size and random state.
- Valid numerical ranges.
- Allowed categorical values.

The file `config.example.py` is also provided as a configuration reference.

## 6. Dataset Preparation

The original dataset can be downloaded from the Kaggle source listed above.

For running the complete data processing workflow, place the downloaded CSV file at:

```text
data/raw/StudentPerformanceFactors.csv
```

The project configuration uses this location as the raw dataset path.

## 7. Running the Streamlit Application

To start the application, run:

```bash
streamlit run app.py
```

Streamlit will provide a local URL to open the application in a web browser.

Users can enter student information to receive:

- A predicted exam score.
- An anomaly detection result.
- An anomaly score.
- A visualization of selected numerical student inputs.

The application uses the trained models and preprocessing files stored in the `models/` directory.

## 8. Running Tests

The project uses pytest for automated testing.

Run all tests from the project root directory using:

```bash
python -m pytest
```

The tests cover data loading, validation, cleaning, exploration, visualization, transformation, export, summary, regression, anomaly detection, model evaluation, and AI prediction.

## 9. Project Structure

```text
ARTI303-Group-Project/
│
├── AI_Prediction.py
├── Anomaly_Detection.py
├── Clean.py
├── Evaluate_Anomaly.py
├── Evaluate_Regression.py
├── Explore.py
├── Export.py
├── Load.py
├── Regression.py
├── Summary.py
├── Transform.py
├── Validate.py
├── Visualize.py
│
├── app.py
├── compare_models.py
├── config.py
├── config.example.py
├── requirements.txt
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── results/
│
├── visualizations/
│
└── tests/
    ├── test_ai_prediction.py
    ├── test_anomaly_detection.py
    ├── test_clean.py
    ├── test_evaluate_anomaly.py
    ├── test_evaluate_regression.py
    ├── test_explore.py
    ├── test_export.py
    ├── test_load.py
    ├── test_regression.py
    ├── test_summary.py
    ├── test_transform.py
    ├── test_validate.py
    └── test_visualize.py
```

## 10. Limitations

- The predicted exam score is an estimate and may not represent the student's actual exam result.
- An anomaly indicates an unusual input pattern and does not necessarily mean poor academic performance or incorrect information.
- Predictions depend on the quality and characteristics of the training data.

## 11. AI Documentation

Additional information about the AI implementation and results is available in:

- `AI_Prediction_Documentation.md`
- `AI_Results.md`