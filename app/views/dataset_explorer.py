import numpy as np
import pandas as pd
import streamlit as st

from utils import (
    CLASS_NAMES,
    load_train_data,
    load_test_data
)


def dataset_page():

    st.title("Dataset Explorer")
    st.caption("UCI Human Activity Recognition Dataset")

    indicators = {
        "Samples": "10,299",
        "Participants": 30,
        "Features": 561,
        "Classes": 6
    }

    for column, (label, value) in zip(
        st.columns(4), indicators.items()
    ):
        column.metric(label, value)

    st.markdown("""
    The UCI HAR dataset contains features extracted
    from smartphone accelerometer and gyroscope signals.

    Training and test partitions contain different
    participants.
    """)

    st.link_button(
        "Original UCI Dataset",
        "https://archive.ics.uci.edu/dataset/240/"
        "human+activity+recognition+using+smartphones"
    )

    selected = st.radio(
        "Dataset Partition",
        ["Training Set", "Test Set"],
        horizontal=True
    )

    if selected == "Training Set":
        X, y, subjects = load_train_data()
    else:
        X, y, subjects = load_test_data()

    col1, col2, col3 = st.columns(3)

    col1.metric("Samples", len(X))
    col2.metric("Participants", subjects.nunique())
    col3.metric("Features", X.shape[1])

    st.divider()
    st.header("Activity Distribution")

    counts = (
        y.value_counts()
        .sort_index()
        .rename(index=CLASS_NAMES)
    )

    st.bar_chart(counts)

    st.header("Participant Distribution")

    subject_counts = subjects.value_counts().sort_index()

    subject_counts.index = (
        subject_counts.index.astype(int).astype(str)
    )

    st.bar_chart(subject_counts)

    st.divider()
    st.header("Feature Explorer")

    feature = st.selectbox(
        "Select Feature",
        X.columns.tolist()
    )

    st.dataframe(
        X[feature].describe().to_frame("Value")
    )

    counts, bins = np.histogram(
        X[feature].to_numpy(),
        bins=30
    )

    histogram = pd.DataFrame({
        "Feature Value": (bins[:-1] + bins[1:]) / 2,
        "Frequency": counts
    })

    st.bar_chart(
        histogram,
        x="Feature Value",
        y="Frequency"
    )

    st.divider()
    st.header("Dataset Preview")

    features = st.multiselect(
        "Select Features",
        X.columns.tolist(),
        default=X.columns[:5].tolist()
    )

    preview = X[features].head(100).copy()

    preview["Activity"] = (
        y.iloc[:100].map(CLASS_NAMES).to_numpy()
    )

    preview["Subject_ID"] = (
        subjects.iloc[:100].to_numpy()
    )

    st.dataframe(preview, width="stretch")