
# ==================================================
# HAR INTELLIGENCE
# Activity Prediction Module
# ==================================================

import hashlib

import numpy as np
import pandas as pd
import streamlit as st

from utils import (
    CLASS_NAMES,
    ACTIVITY_LABELS_TR,
    ACTIVITY_ICONS,
    load_test_data,
    predict_activity,
    create_prediction_table
)


# 01 - Single Sample Prediction

def sample_prediction():

    X_test, y_test, subjects = load_test_data()

    st.subheader("Select a Test Sample")

    mode = st.radio(
        "Selection Method",
        ["By Sample Index", "By Activity"],
        horizontal=True
    )

    if mode == "By Sample Index":

        index = st.number_input(
            "Sample Index",
            min_value=0,
            max_value=len(X_test) - 1,
            value=0,
            step=1
        )

    else:

        activity = st.selectbox(
            "Activity",
            list(CLASS_NAMES),
            format_func=lambda x: CLASS_NAMES[x]
        )

        indices = np.flatnonzero(
            y_test.to_numpy() == activity
        )

        index = st.selectbox(
            "Sample Index",
            indices.tolist()
        )

    index = int(index)

    sample = X_test.iloc[[index]]
    true_label = int(y_test.iloc[index])

    col1, col2, col3 = st.columns(3)

    col1.metric("Sample Index", index)

    col2.metric(
        "Subject ID",
        int(subjects.iloc[index])
    )

    col3.metric("Features", sample.shape[1])

    with st.expander("Inspect Input Features"):

        feature_table = pd.DataFrame({
            "Feature": sample.columns,
            "Value": sample.iloc[0].to_numpy()
        })

        st.dataframe(
            feature_table,
            hide_index=True,
            width="stretch"
        )

        st.download_button(
            "Download Sample",
            sample.to_csv(index=False),
            file_name="har_sample.csv",
            mime="text/csv",
            on_click="ignore"
        )

    if st.button(
        "Predict Activity",
        type="primary",
        width="stretch",
        key="single_prediction"
    ):

        try:

            result = predict_activity(sample)

            st.session_state["single_result"] = (
                index, result
            )

        except Exception as error:

            st.session_state.pop(
                "single_result", None
            )

            st.error(str(error))

    saved = st.session_state.get("single_result")

    if saved is None or saved[0] != index:
        return

    result = saved[1]

    predicted = int(
        result["predictions"][0]
    )

    st.divider()
    st.header("Prediction Result")

    col1, col2 = st.columns(2)

    for column, label, title in [
        (col1, predicted, "Predicted Activity"),
        (col2, true_label, "Actual Activity")
    ]:

        with column:

            with st.container(border=True):

                st.caption(title)

                st.markdown(
                    f"# {ACTIVITY_ICONS[label]}"
                )

                st.subheader(
                    CLASS_NAMES[label]
                )

                st.write(
                    ACTIVITY_LABELS_TR[label]
                )

    if predicted == true_label:

        st.success("Correct Classification")

    else:

        st.warning("Incorrect Classification")

    st.metric(
        "Model Prediction Time",
        f"{result['prediction_time_ms']:.3f} ms"
    )

    scores = pd.DataFrame({

        "Activity": list(CLASS_NAMES.values()),

        "Decision Score":
            result["decision_scores"][0]
    })

    st.subheader("SVM Decision Scores")

    st.bar_chart(
        scores.set_index("Activity"),
        horizontal=True
    )

    st.caption(
        "Decision scores are not calibrated "
        "probabilities or confidence percentages."
    )


# 02 - Balanced Example Dataset

def create_example_dataset():

    X_test, y_test, _ = load_test_data()

    example_indices = []

    for class_id in CLASS_NAMES:

        indices = np.flatnonzero(
            y_test.to_numpy() == class_id
        )

        example_indices.extend(
            indices[:2].tolist()
        )

    example_data = X_test.iloc[
        example_indices
    ].copy()

    return example_data.reset_index(drop=True)


# 03 - Batch Prediction

def batch_prediction():

    st.subheader("CSV-Based Batch Prediction")

    st.write(
        "Upload a CSV file containing the 561 "
        "normalized features expected by the model."
    )

    st.info(
        "The example CSV contains 12 samples: "
        "two samples from each of the six "
        "activity classes."
    )

    example_data = create_example_dataset()

    st.download_button(
        label="Download Example CSV",
        data=example_data.to_csv(index=False),
        file_name="har_example.csv",
        mime="text/csv",
        on_click="ignore"
    )

    uploaded = st.file_uploader(
        "Upload Feature CSV",
        type=["csv"]
    )

    if uploaded is None:

        st.session_state.pop(
            "batch_result", None
        )

        return

    file_id = hashlib.sha256(
        uploaded.getvalue()
    ).hexdigest()

    try:

        uploaded.seek(0)

        data = pd.read_csv(uploaded)

        if data.empty:

            st.error("The uploaded CSV is empty.")

            return

        if len(data) > 10000:

            st.error(
                "Maximum 10,000 samples per upload."
            )

            return

        col1, col2 = st.columns(2)

        col1.metric("Samples", len(data))

        col2.metric("Features", data.shape[1])

        st.subheader("Uploaded Dataset Preview")

        st.dataframe(
            data.head(),
            width="stretch"
        )

        if st.button(
            "Predict All Activities",
            type="primary",
            width="stretch",
            key="batch_prediction"
        ):

            st.session_state.pop(
                "batch_result", None
            )

            with st.spinner(
                "Running model inference..."
            ):

                result = predict_activity(data)

            st.session_state["batch_result"] = (
                file_id, result
            )

        saved = st.session_state.get(
            "batch_result"
        )

        if saved is None or saved[0] != file_id:
            return

        result = saved[1]

        results = create_prediction_table(
            result["predictions"]
        )

        st.divider()

        st.header("Batch Prediction Results")

        st.success(
            f"{len(results)} predictions completed."
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Predictions",
            len(results)
        )

        col2.metric(
            "Prediction Time",
            f"{result['prediction_time_ms']:.3f} ms"
        )

        col3.metric(
            "Detected Activities",
            results["Predicted_Activity"].nunique()
        )

        st.dataframe(
            results,
            hide_index=True,
            width="stretch"
        )

        st.subheader(
            "Predicted Activity Distribution"
        )

        distribution = (
            results["Predicted_Activity"]
            .value_counts()
            .reindex(
                list(CLASS_NAMES.values()),
                fill_value=0
            )
        )

        st.bar_chart(
            distribution,
            horizontal=True
        )

        st.download_button(
            label="Download Predictions",
            data=results.to_csv(index=False),
            file_name="har_predictions.csv",
            mime="text/csv",
            on_click="ignore"
        )

    except Exception as error:

        st.session_state.pop(
            "batch_result", None
        )

        st.error(
            f"Prediction Error: {error}"
        )


# 04 - Activity Prediction Page

def prediction_page():

    st.title("Activity Prediction")

    st.caption(
        "Live Inference | Optimized RBF SVM"
    )

    st.info(
        "The model requires 561 precomputed "
        "sensor features. Raw smartphone "
        "sensor signals are not supported."
    )

    tab1, tab2 = st.tabs([

        "Single Prediction",

        "Batch Prediction"
    ])

    with tab1:

        sample_prediction()

    with tab2:

        batch_prediction()
