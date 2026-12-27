# 🌪️ Cyclone Detection and Intensity Estimation Using Machine Learning

An AI-based system for detecting tropical cyclones and estimating their wind intensity using historical meteorological and atmospheric data. The project integrates ERA5 reanalysis data and IBTrACS historical cyclone records to develop machine learning models for cyclone analysis.

The system uses **Random Forest Classification** for cyclone detection and **Random Forest Regression** for wind intensity estimation. An interactive Streamlit application allows users to upload weather observation datasets, perform predictions, visualize results, and download analysis reports.

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Objectives](#-objectives)
3. [System Architecture](#-system-architecture)
4. [Datasets](#-datasets)
5. [Machine Learning Models](#-machine-learning-models)
6. [Feature Engineering](#-feature-engineering)
7. [Model Performance](#-model-performance)
8. [Application Features](#-application-features)
9. [Project Structure](#-project-structure)
10. [Technologies Used](#-technologies-used)
11. [Installation and Setup](#-installation-and-setup)
12. [Running the Application](#-running-the-application)
13. [Input Dataset Format](#-input-dataset-format)
14. [Demo Datasets](#-demo-datasets)
15. [Limitations](#-limitations)
16. [Future Scope](#-future-scope)
17. [Team Project](#-team-project)

---

## 📖 Project Overview

Tropical cyclones are powerful atmospheric systems that can cause significant damage to coastal regions and surrounding areas. Identifying cyclone activity and estimating its intensity are important tasks in understanding and monitoring these weather systems.

This project develops a machine learning-based cyclone analysis system using historical atmospheric observations.

The system consists of two primary components:

**1. Cyclone Detection**

A Random Forest Classification model analyzes atmospheric and meteorological parameters to determine whether an observation represents cyclone activity or non-cyclone conditions.

**2. Cyclone Intensity Estimation**

A Random Forest Regression model estimates cyclone wind intensity in knots using meteorological observations and derived features.

Both models are integrated into a Streamlit web application that provides an interactive interface for uploading datasets and visualizing prediction results.

**Note:** This project focuses on historical data analysis and machine learning-based prediction. It is not an operational weather forecasting or early-warning system.

---

## 🎯 Objectives

- Develop an automated system for tropical cyclone detection using machine learning.
- Estimate cyclone wind intensity from atmospheric observations.
- Integrate ERA5 meteorological data with IBTrACS historical cyclone records.
- Perform data preprocessing, cleaning, and feature engineering.
- Evaluate classification and regression models using appropriate performance metrics.
- Develop an interactive dashboard for cyclone analysis and visualization.

---

## 🏗️ System Architecture

The overall workflow of the project is:

```text
       Historical Data Sources
                |
        +-------+-------+
        |               |
      ERA5            IBTrACS
        |               |
        +-------+-------+
                |
        Data Integration
                |
        Data Preprocessing
                |
        Feature Engineering
                |
        +-------+-------+
        |               |
  Cyclone Detection   Intensity Estimation
        |               |
  Random Forest       Random Forest
  Classifier          Regressor
        |               |
        +-------+-------+
                |
        Prediction Results
                |
        Streamlit Dashboard
                |
       Visualization & CSV
             Download
```

### Workflow

1. Historical cyclone observations are obtained from IBTrACS.
2. Corresponding atmospheric variables are obtained from ERA5.
3. The datasets are cleaned, integrated, and prepared for machine learning.
4. Feature engineering generates additional meteorological parameters.
5. The detection model identifies cyclone and non-cyclone observations.
6. The intensity model estimates wind speed for cyclone-track observations.
7. Results are presented through the Streamlit dashboard.

---

## 🌍 Datasets

The project uses two primary datasets.

### 1. IBTrACS – International Best Track Archive for Climate Stewardship

IBTrACS is a historical tropical cyclone database that combines cyclone best-track information from multiple meteorological agencies.

It provides information such as:

- Cyclone identification (SID).
- Date and time of observations.
- Latitude and longitude.
- Maximum sustained wind speed.
- Historical cyclone track information.

IBTrACS is used as the primary source of historical cyclone observations and intensity information.

Dataset: https://www.ncei.noaa.gov/products/international-best-track-archive

### 2. ERA5 – Atmospheric Reanalysis Dataset

ERA5 is a global atmospheric reanalysis dataset provided by the European Centre for Medium-Range Weather Forecasts (ECMWF).

It provides historical atmospheric and surface meteorological variables, including:

- 10-metre zonal wind (u10).
- 10-metre meridional wind (v10).
- 2-metre temperature (t2m).
- 2-metre dewpoint temperature (d2m).
- Mean sea-level pressure (msl).
- Sea-surface temperature (sst).

ERA5 provides the atmospheric information used by the machine learning models.

Dataset: https://www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5

---

## 🤖 Machine Learning Models

The project implements two independent machine learning models.

### 1. Cyclone Detection – Random Forest Classifier

The cyclone detection component identifies whether a given atmospheric observation represents cyclone or non-cyclone conditions.

**Algorithm:** Random Forest Classification

**Input features:**

- Latitude and longitude.
- Zonal and meridional wind components.
- Wind speed.
- Temperature.
- Dewpoint temperature.
- Temperature-dewpoint difference.
- Mean sea-level pressure.
- Seasonal month features.

**Output:**

| Prediction | Meaning |
|---|---|
| 1 | Cyclone Detected |
| 0 | No Cyclone Detected |

The model also provides a cyclone probability score, which represents its estimated confidence in the cyclone class.

The trained classifier uses 300 decision trees and median imputation for missing feature values.

### 2. Cyclone Intensity Estimation – Random Forest Regressor

The intensity estimation component predicts cyclone wind intensity using historical track information and atmospheric variables.

**Algorithm:** Random Forest Regression

**Configuration:** 200 decision trees.

**Input features:**

- Latitude and longitude.
- Zonal and meridional wind components.
- Wind speed.
- Temperature and dewpoint temperature.
- Temperature-dewpoint difference.
- Mean sea-level pressure.
- Sea-surface temperature.
- Cyclone movement speed.
- Cyclone age.
- Seasonal month features.

**Output:**

Estimated cyclone wind intensity in knots.

The intensity pipeline uses a separately saved median imputer and scaler before passing the processed features to the trained regression model.

---

## ⚙️ Feature Engineering

Feature engineering transforms the original meteorological observations into meaningful parameters that improve model learning.

The project derives the following features:

| Feature | Description |
|---|---|
| wind_speed | Magnitude of the 10-metre wind vector |
| t2m_C | 2-metre temperature converted to Celsius |
| d2m_C | Dewpoint temperature converted to Celsius |
| temp_dewpoint_diff | Difference between temperature and dewpoint |
| msl_hPa | Mean sea-level pressure converted to hPa |
| sst_C | Sea-surface temperature in Celsius |
| movement_speed_kmh | Estimated cyclone movement speed |
| cyclone_age_hours | Elapsed time since the first track observation |
| month_sin | Sine transformation of the observation month |
| month_cos | Cosine transformation of the observation month |

The zonal and meridional wind components are also retained as independent model features.

These derived features help represent atmospheric conditions, cyclone movement, and seasonal patterns.

---

## 📊 Model Performance

The models were evaluated using separate training, validation, and test datasets.

### Dataset Splitting

The data was divided chronologically to reduce temporal data leakage.

| Dataset | Period | Cyclones |
|---|---|---:|
| Training | 2000–2018 | 178 |
| Validation | 2019–2021 | 31 |
| Testing | 2022–2025 | 55 |
| **Total** | **2000–2025** | **264** |

The positive cyclone observations were divided into 6,009 training rows, 1,198 validation rows, and 1,610 test rows.

### Cyclone Detection Results

**Validation Performance**

| Metric | Score |
|---|---:|
| Accuracy | 93.36% |
| Precision | 95.37% |
| Recall | 91.15% |
| F1-Score | 93.21% |
| ROC-AUC | 0.9802 |

**Held-out Test Performance**

| Metric | Score |
|---|---:|
| Accuracy | 94.81% |
| Precision | 96.34% |
| Recall | 93.17% |
| F1-Score | 94.73% |
| ROC-AUC | 0.9892 |

Test confusion matrix:

| | Predicted No Cyclone | Predicted Cyclone |
|---|---:|---:|
| Actual No Cyclone | 1553 | 57 |
| Actual Cyclone | 110 | 1500 |

**Important evaluation note:** The negative samples were constructed as synthetic background observations sampled at least 500 km from known cyclone observations at the same timestamp. Therefore, these scores describe performance on the constructed balanced test dataset and should not be interpreted as verified operational detection accuracy.

### Cyclone Intensity Estimation Results

The regression model was evaluated using held-out test observations.

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 10.27 knots |
| Root Mean Squared Error (RMSE) | 14.28 knots |
| R² Score | 0.5829 |

The results indicate that the model learns meaningful relationships between atmospheric conditions and cyclone wind intensity, although prediction errors remain significant for some observations, particularly at higher intensities.

### Evaluation Metrics

- **Accuracy:** Overall proportion of correct classification predictions.
- **Precision:** Proportion of predicted cyclone observations that are actual cyclone observations.
- **Recall:** Proportion of actual cyclone observations correctly identified.
- **F1-Score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Measures the classifier's ability to distinguish between the two classes across probability thresholds.
- **MAE:** Average absolute difference between actual and predicted wind intensity.
- **RMSE:** Square root of the average squared prediction error.
- **R² Score:** Measures the proportion of target variance explained by the regression model.

---

## 🖥️ Application Features

The project includes an interactive Streamlit dashboard.

### Main Features

- CSV dataset upload.
- Automatic cyclone detection.
- Cyclone probability visualization.
- Wind intensity estimation for cyclone tracks.
- Predicted wind intensity graphs.
- Actual versus predicted wind comparison when actual wind observations are available.
- Track-level MAE, RMSE, and R² calculations when actual wind data is available.
- Detailed prediction tables.
- Downloadable analysis results in CSV format.

### Application Workflow

1. Open the Streamlit application.
2. Upload a supported CSV dataset.
3. Select the analysis option.
4. Run cyclone detection and intensity estimation where applicable.
5. View the prediction results and visualizations.
6. Download the generated results.

---

## 📁 Project Structure

```text
AI Cyclone/
│
├── app/
│   └── streamlit_app.py
│
├── src/
│   ├── detection.py
│   ├── intensity.py
│   └── Other preprocessing,
│       training and evaluation scripts
│
├── models/
│   ├── final_cyclone_detection_model.joblib
│   ├── detection_features.joblib
│   ├── final_wind_intensity_model.pkl
│   ├── wind_intensity_imputer.pkl
│   └── wind_intensity_scaler.pkl
│
├── data/
│   └── Demo and historical datasets
│
├── notebooks/
│   └── Jupyter notebooks
│
├── outputs/
│   └── Evaluation results and generated files
│
├── README.md
├── requirements.txt
└── .gitignore
```

Some datasets and generated output files may be excluded from the distributed project to reduce its size.

The five trained model artifacts listed above are required for the application.

---

## 💻 Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Scikit-learn | Machine learning algorithms |
| Random Forest | Classification and regression |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Xarray | Meteorological dataset handling |
| NetCDF4 | NetCDF data access |
| Joblib | Saving and loading trained models |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Streamlit | Interactive web application |
| Jupyter Notebook | Data exploration and experimentation |

---

## 🚀 Installation and Setup

Follow these steps to run the project on your local machine.

### Prerequisites

Install the following:

- Python 3.13 (64-bit recommended).
- Visual Studio Code.
- Git (optional, if cloning through GitHub).

**Important:** The saved model artifacts were developed using scikit-learn 1.6.1. Use this version to maintain compatibility when loading the models.

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Alternatively, download the repository as a ZIP file and extract it.

### Step 2: Open the Project

Open the extracted `AI Cyclone` folder in Visual Studio Code.

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Upgrade pip

```bash
python -m pip install --upgrade pip
```

### Step 6: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

Ensure that `requirements.txt` contains:

```text
scikit-learn==1.6.1
```

### Step 7: Run the Application

```bash
python -m streamlit run app/streamlit_app.py
```

The application will open in your default web browser.

If it does not open automatically, use the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

---

## 📄 Input Dataset Format

The application accepts CSV files containing the required meteorological observations.

### Detection Input

The detection component uses atmospheric variables such as:

```text
u10, v10, t2m, d2m, msl, sst
```

Latitude and longitude are also required.

### Intensity Estimation Input

The intensity component requires a cyclone-track dataset containing the following columns:

| Column | Description |
|---|---|
| SID | Cyclone identification |
| ISO_TIME | Observation timestamp |
| LAT | Latitude |
| LON | Longitude |
| u10 | Zonal wind component |
| v10 | Meridional wind component |
| t2m | 2-metre temperature |
| d2m | 2-metre dewpoint temperature |
| msl | Mean sea-level pressure |
| sst | Sea-surface temperature |

`USA_WIND` can be included when actual wind observations are available for comparison and evaluation.

**Important input conditions:**

- Intensity estimation expects observations belonging to one cyclone SID per uploaded track.
- Observations should contain valid timestamps and geographic coordinates.
- Missing supported meteorological feature values are handled by the saved imputation pipeline.
- CSV column names must match the expected input format.
- A dataset without cyclone-track information can be used for detection-only analysis.

---

## 🧪 Demo Datasets

The project includes historical examples used to demonstrate the application.

### 1. Cyclone Mocha (2023)

- Historical cyclone SID: `2023129N08091`
- 51 observations.
- Observation period: 8–15 May 2023.
- Used to demonstrate cyclone detection and wind intensity estimation.

### 2. Cyclone Biparjoy (2023)

- Historical cyclone SID: `2023156N10067`
- 113 observations.
- Used for additional cyclone-track testing and model analysis.

### 3. No-Cyclone Dataset

- 20 background observations.
- Used to demonstrate detection under non-cyclone conditions.

These datasets provide examples of how the application processes cyclone-track observations and background atmospheric conditions.

---

## ⚠️ Limitations

- The project relies on historical meteorological and cyclone observations.
- The detection evaluation uses constructed synthetic negative samples, which may not represent all real-world atmospheric conditions.
- Intensity predictions can have significant errors for some observations, particularly during high-intensity periods.
- The application does not currently integrate live weather feeds or real-time satellite imagery.
- The system does not perform cyclone trajectory prediction.
- The application is intended for academic demonstration and research, not operational cyclone warnings.

---

## 🔮 Future Scope

Potential improvements include:

- Integrating real-time ERA5-compatible or other live meteorological data sources.
- Exploring satellite imagery-based cyclone detection using deep learning.
- Improving intensity estimation using additional atmospheric and oceanic features.
- Developing cyclone trajectory prediction models.
- Expanding evaluation using more diverse background atmospheric observations.
- Adding geographical cyclone-track visualization.
- Improving the dashboard with additional analytical tools.

---

## 👥 Team Project

**Project Title:** Cyclone Detection and Intensity Estimation Using Machine Learning

**Project Type:** 5th Semester Mini Project

**Institution:** Alva's Institute of Engineering & Technology

**Department:** Artificial Intelligence and Machine Learning

**Team Members:** Add the names of all project contributors here.

---

## 📚 References

1. NOAA, *International Best Track Archive for Climate Stewardship (IBTrACS)*. https://www.ncei.noaa.gov/products/international-best-track-archive
2. ECMWF, *ERA5 Reanalysis Dataset*. https://www.ecmwf.int/en/forecasts/dataset/ecmwf-reanalysis-v5
3. Scikit-learn Documentation. https://scikit-learn.org/stable/
4. Streamlit Documentation. https://docs.streamlit.io/

---

## 📜 Disclaimer

This project was developed as an academic mini-project to explore the application of machine learning in tropical cyclone detection and intensity estimation. The predictions are experimental and should not be used as a replacement for official meteorological forecasts or disaster-management warnings.

**Developed as part of the 5th Semester Mini Project – Artificial Intelligence and Machine Learning.**