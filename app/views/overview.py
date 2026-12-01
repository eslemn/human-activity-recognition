import pandas as pd
import streamlit as st

from utils import (
    CLASS_NAMES,
    ACTIVITY_LABELS_TR,
    ACTIVITY_ICONS,
    load_metadata,
    show_figure
)


def overview_page():

    metadata = load_metadata()
    metrics = metadata["test_metrics"]

    st.title("HAR Intelligence")
    st.caption("Human Activity Recognition | Research Platform")

    st.markdown("""
    ### Research Objective

    Classification of human activities using
    smartphone sensor features and machine
    learning algorithms.
    """)

    st.divider()
    st.header("Independent Test Performance")

    indicators = {
        "Accuracy": f"{metrics['accuracy']:.2%}",
        "Macro F1": f"{metrics['f1_macro']:.2%}",
        "ROC-AUC": f"{metadata['test_macro_roc_auc']:.4f}",
        "MCC": f"{metrics['mcc']:.4f}"
    }

    for column, (label, value) in zip(
        st.columns(4), indicators.items()
    ):
        with column:
            with st.container(border=True):
                st.metric(label, value)

    indicators = {
        "Total Samples": "10,299",
        "Participants": 30,
        "Features": 561,
        "Activities": 6
    }

    for column, (label, value) in zip(
        st.columns(4), indicators.items()
    ):
        column.metric(label, value)

    st.divider()
    st.header("Supported Activities")

    columns = st.columns(3)

    for class_id, name in CLASS_NAMES.items():

        with columns[class_id % 3]:
            with st.container(border=True):
                st.markdown(f"## {ACTIVITY_ICONS[class_id]}")
                st.markdown(f"**{name}**")
                st.caption(ACTIVITY_LABELS_TR[class_id])

    st.divider()
    st.header("Final Model Configuration")

    configuration = {
        "Algorithm": "RBF SVM",
        "Kernel": "RBF",
        "C": "10",
        "Gamma": "0.01",
        "Features": "561",
        "Training Samples": "7352",
        "Training Subjects": "21",
        "Test Samples": "2947",
        "Test Subjects": "9",
        "Validation": "10-Fold StratifiedGroupKFold",
        "CV Macro F1": f"{metadata['cv_macro_f1']:.4f}"
    }

    st.dataframe(
        pd.DataFrame(
            configuration.items(),
            columns=["Parameter", "Value"]
        ),
        hide_index=True,
        width="stretch"
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Correct Predictions",
        metadata["test_correct_predictions"]
    )

    col2.metric(
        "Incorrect Predictions",
        metadata["test_incorrect_predictions"]
    )

    st.progress(float(metrics["accuracy"]))

    st.divider()
    st.header("Class-Based Performance")

    show_figure("final_class_performance.png")

    st.info(
        "This application uses 561 precomputed "
        "sensor features, not live smartphone signals."
    )