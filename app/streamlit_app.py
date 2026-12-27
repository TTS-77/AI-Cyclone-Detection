
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ==================================================
# PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.detection import load_detector
from src.intensity import (
    prepare_intensity_features,
    load_intensity_model
)

st.set_page_config(
    page_title="Cyclone Detection & Intensity Estimation",
    page_icon="🌀",
    layout="centered"
)

# ==================================================
# COMPACT DARK-THEME STYLING
# ==================================================

st.markdown("""
<style>
    .block-container {
        max-width: 1050px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1 {
        font-size: 29px !important;
        font-weight: 700 !important;
    }

    h2 {
        font-size: 23px !important;
    }

    h3 {
        font-size: 18px !important;
    }

    div[data-testid="stMetric"] {
        background-color: rgba(128,128,128,0.08);
        border: 1px solid rgba(128,128,128,0.15);
        padding: 13px;
        border-radius: 9px;
    }

    div[data-testid="stMetricLabel"] {
        font-size: 13px;
    }

    .description {
        color: #999999;
        font-size: 13px;
    }

    div[data-testid="stFileUploader"] {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ==================================================
# MODEL LOADING
# ==================================================

@st.cache_resource
def get_detection_model():
    return load_detector()


@st.cache_resource
def get_intensity_model():
    return load_intensity_model()


# ==================================================
# BACKGROUND WEATHER FEATURE PREPARATION
# ==================================================

def prepare_background_features(df):

    data = df.copy()

    data["ISO_TIME"] = pd.to_datetime(
        data["ISO_TIME"], errors="coerce"
    )

    for col in [
        "LAT", "LON", "u10", "v10",
        "t2m", "d2m", "msl", "sst"
    ]:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    month = data["ISO_TIME"].dt.month

    data["wind_speed"] = np.sqrt(
        data["u10"] ** 2 + data["v10"] ** 2
    )

    data["t2m_C"] = data["t2m"] - 273.15
    data["d2m_C"] = data["d2m"] - 273.15

    data["temp_dewpoint_diff"] = (
        data["t2m_C"] - data["d2m_C"]
    )

    data["msl_hPa"] = data["msl"] / 100

    data["month_sin"] = np.sin(
        2 * np.pi * month / 12
    )

    data["month_cos"] = np.cos(
        2 * np.pi * month / 12
    )

    return data


# ==================================================
# HEADER
# ==================================================

st.title("Cyclone Detection & Intensity Estimation")

st.markdown(
    '<p class="description">'
    'Machine learning-based analysis of atmospheric '
    'conditions and cyclone wind intensity.'
    '</p>',
    unsafe_allow_html=True
)

st.divider()


# ==================================================
# FILE UPLOAD
# ==================================================

st.subheader("Upload Weather Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

st.caption(
    "Cyclone-track datasets support detection and intensity estimation. "
    "Background-weather datasets support detection only."
)


if uploaded_file is not None:

    try:

        observations = pd.read_csv(uploaded_file)

        required_columns = [
            "ISO_TIME", "LAT", "LON",
            "u10", "v10", "t2m",
            "d2m", "msl", "sst"
        ]

        missing = [
            col for col in required_columns
            if col not in observations.columns
        ]

        if missing:

            st.error(
                "Missing required columns: "
                + ", ".join(missing)
            )

        else:

            observations["ISO_TIME"] = pd.to_datetime(
                observations["ISO_TIME"],
                errors="coerce"
            )

            observations = observations.dropna(
                subset=["ISO_TIME"]
            ).reset_index(drop=True)

            if observations.empty:

                st.error("No valid observations found.")

            else:

                is_cyclone_track = "SID" in observations.columns

                if is_cyclone_track:

                    if observations["SID"].nunique() != 1:

                        st.error(
                            "Please upload observations for one "
                            "cyclone SID at a time."
                        )
                        st.stop()

                    observations = observations.sort_values(
                        "ISO_TIME"
                    ).reset_index(drop=True)

                    if len(observations) < 2:

                        st.error(
                            "At least two observations are required "
                            "for intensity estimation."
                        )
                        st.stop()

                # ------------------------------------------
                # DATASET OVERVIEW
                # ------------------------------------------

                st.divider()
                st.subheader("Dataset Overview")

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Observations",
                    len(observations)
                )

                c2.metric(
                    "Dataset Type",
                    "Cyclone Track" if is_cyclone_track
                    else "Background Weather"
                )

                c3.metric(
                    "Missing Values",
                    int(observations.isna().sum().sum())
                )

                with st.expander("View uploaded dataset"):
                    st.dataframe(
                        observations,
                        use_container_width=True
                    )

                # ------------------------------------------
                # RUN ANALYSIS
                # ------------------------------------------

                st.divider()

                if st.button(
                    "Run Cyclone Analysis",
                    type="primary",
                    use_container_width=True
                ):

                    try:

                        with st.spinner(
                            "Analysing weather observations..."
                        ):

                            # FEATURE PREPARATION

                            if is_cyclone_track:

                                prepared = prepare_intensity_features(
                                    observations
                                )

                            else:

                                prepared = prepare_background_features(
                                    observations
                                )

                            # DETECTION MODEL

                            detector, detection_features = (
                                get_detection_model()
                            )

                            X_detection = prepared[
                                detection_features
                            ].apply(
                                pd.to_numeric,
                                errors="coerce"
                            )

                            predictions = detector.predict(
                                X_detection
                            )

                            probabilities = detector.predict_proba(
                                X_detection
                            )

                            classes = list(detector.classes_)
                            cyclone_index = classes.index(1)

                            cyclone_probability = (
                                probabilities[:, cyclone_index] * 100
                            )

                            results = pd.DataFrame({
                                "Date": prepared["ISO_TIME"],
                                "Detection": [
                                    "Cyclone" if p == 1
                                    else "No Cyclone"
                                    for p in predictions
                                ],
                                "Cyclone_Probability": (
                                    cyclone_probability
                                )
                            })

                            # INTENSITY MODEL

                            if is_cyclone_track:

                                model, imputer, scaler = (
                                    get_intensity_model()
                                )

                                intensity_features = [
                                    "LAT", "LON", "u10", "v10",
                                    "wind_speed", "t2m_C", "d2m_C",
                                    "temp_dewpoint_diff", "msl_hPa",
                                    "sst_C", "movement_speed_kmh",
                                    "cyclone_age_hours",
                                    "month_sin", "month_cos"
                                ]

                                X_intensity = prepared[
                                    intensity_features
                                ].apply(
                                    pd.to_numeric,
                                    errors="coerce"
                                )

                                X_imputed = imputer.transform(
                                    X_intensity
                                )

                                X_scaled = scaler.transform(
                                    X_imputed
                                )

                                intensity_predictions = model.predict(
                                    X_scaled
                                )

                                results["Predicted_Wind_knots"] = (
                                    intensity_predictions
                                )

                                results["Predicted_Wind_kmh"] = (
                                    intensity_predictions * 1.852
                                )

                                if "USA_WIND" in prepared.columns:

                                    results["Actual_Wind_knots"] = (
                                        pd.to_numeric(
                                            prepared["USA_WIND"],
                                            errors="coerce"
                                        )
                                    )

                                    results["Absolute_Error_knots"] = (
                                        np.abs(
                                            results["Actual_Wind_knots"]
                                            - results["Predicted_Wind_knots"]
                                        )
                                    )

                            # ==================================
                            # RESULTS
                            # ==================================

                            st.divider()
                            st.header("Analysis Results")

                            total = len(results)
                            detected = int(np.sum(predictions == 1))
                            not_detected = total - detected

                            average_probability = float(
                                np.mean(cyclone_probability)
                            )

                            # DETECTION SUMMARY

                            st.subheader("Cyclone Detection")

                            c1, c2, c3, c4 = st.columns(4)

                            c1.metric("Observations", total)
                            c2.metric("Cyclone Detected", detected)
                            c3.metric("No Cyclone", not_detected)

                            c4.metric(
                                "Average Probability",
                                f"{average_probability:.2f}%"
                            )

                            st.caption(
                                "Cyclone probability represents the model's "
                                "estimated likelihood of cyclone conditions, "
                                "not its overall accuracy."
                            )

                            if detected > 0:

                                st.success(
                                    f"Cyclone conditions detected in "
                                    f"{detected} of {total} observations."
                                )

                            else:

                                st.warning(
                                    "No observations were classified "
                                    "as cyclone conditions."
                                )

                            # DETECTION PROBABILITY GRAPH

                            st.subheader(
                                "Detection Probability Over Time"
                            )

                            st.line_chart(
                                results.set_index("Date")[
                                    ["Cyclone_Probability"]
                                ]
                            )

                            st.caption(
                                "Shows how the predicted cyclone probability "
                                "changes throughout the observations."
                            )

                            # ==================================
                            # INTENSITY ESTIMATION
                            # ==================================

                            if is_cyclone_track:

                                st.divider()
                                st.subheader("Wind Intensity Estimation")

                                average_wind = results[
                                    "Predicted_Wind_knots"
                                ].mean()

                                peak_wind = results[
                                    "Predicted_Wind_knots"
                                ].max()

                                c1, c2, c3 = st.columns(3)

                                c1.metric(
                                    "Average Predicted Wind",
                                    f"{average_wind:.2f} knots"
                                )

                                c2.metric(
                                    "Peak Predicted Wind",
                                    f"{peak_wind:.2f} knots"
                                )

                                c3.metric(
                                    "Peak Wind (km/h)",
                                    f"{peak_wind * 1.852:.2f}"
                                )

                                st.caption(
                                    "Wind speed estimated by the trained "
                                    "Random Forest intensity model."
                                )

                                # PREDICTED WIND GRAPH

                                st.subheader(
                                    "Predicted Wind Over Time"
                                )

                                st.line_chart(
                                    results.set_index("Date")[
                                        ["Predicted_Wind_knots"]
                                    ]
                                )

                                # ACTUAL VS PREDICTED

                                if "Actual_Wind_knots" in results.columns:

                                    valid = results.dropna(
                                        subset=["Actual_Wind_knots"]
                                    )

                                    if len(valid) > 1:

                                        st.subheader(
                                            "Actual vs Predicted Wind"
                                        )

                                        st.line_chart(
                                            valid.set_index("Date")[
                                                [
                                                    "Actual_Wind_knots",
                                                    "Predicted_Wind_knots"
                                                ]
                                            ]
                                        )

                                        actual = valid[
                                            "Actual_Wind_knots"
                                        ].to_numpy(dtype=float)

                                        predicted = valid[
                                            "Predicted_Wind_knots"
                                        ].to_numpy(dtype=float)

                                        mae = np.mean(
                                            np.abs(actual - predicted)
                                        )

                                        rmse = np.sqrt(
                                            np.mean(
                                                (actual - predicted) ** 2
                                            )
                                        )

                                        denominator = np.sum(
                                            (actual - actual.mean()) ** 2
                                        )

                                        r2 = (
                                            1 - np.sum(
                                                (actual - predicted) ** 2
                                            ) / denominator
                                            if denominator > 0
                                            else np.nan
                                        )

                                        st.caption(
                                            "Actual wind comes from the "
                                            "uploaded dataset. Predicted wind "
                                            "comes from the ML model."
                                        )

                                        st.subheader(
                                            "Intensity Evaluation"
                                        )

                                        m1, m2, m3 = st.columns(3)

                                        m1.metric(
                                            "MAE",
                                            f"{mae:.2f} knots"
                                        )

                                        m2.metric(
                                            "RMSE",
                                            f"{rmse:.2f} knots"
                                        )

                                        m3.metric(
                                            "R² Score",
                                            f"{r2:.3f}"
                                            if np.isfinite(r2)
                                            else "N/A"
                                        )

                                        st.caption(
                                            "**MAE:** Average absolute "
                                            "prediction error. "
                                            "**RMSE:** Penalises larger "
                                            "errors more strongly. "
                                            "**R²:** Measures how well "
                                            "predictions explain variation "
                                            "in actual wind speeds."
                                        )

                                        st.caption(
                                            "These metrics describe this "
                                            "uploaded track only. They are "
                                            "not the overall test performance "
                                            "of the trained model."
                                        )

                                    else:

                                        st.info(
                                            "Not enough actual wind "
                                            "observations to evaluate "
                                            "intensity predictions."
                                        )

                            else:

                                st.info(
                                    "This background-weather dataset "
                                    "supports cyclone detection only. "
                                    "Intensity estimation requires "
                                    "cyclone-track history."
                                )

                            # ==================================
                            # DOWNLOAD AND DETAILED RESULTS
                            # ==================================

                            st.divider()

                            csv_data = results.to_csv(
                                index=False
                            ).encode("utf-8")

                            st.download_button(
                                "Download Analysis Results",
                                data=csv_data,
                                file_name="cyclone_analysis_results.csv",
                                mime="text/csv",
                                use_container_width=True
                            )

                            with st.expander(
                                "View Complete Prediction Results"
                            ):

                                st.dataframe(
                                    results,
                                    use_container_width=True,
                                    height=350
                                )

                            st.success(
                                "Analysis completed successfully."
                            )

                    except Exception as error:

                        st.error(
                            f"Analysis failed: {error}"
                        )

    except Exception as error:

        st.error(
            f"Unable to read uploaded CSV: {error}"
        )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Mini Project | Cyclone Detection and Intensity Estimation"
)
