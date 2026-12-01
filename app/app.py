# ==================================================
# HAR INTELLIGENCE
# Main Streamlit Application
# ==================================================

import streamlit as st

from utils import (
    load_model,
    load_metadata,
    validate_model
)

from views import (

    overview_page,

    prediction_page,

    model_comparison_page,

    experimental_analysis_page,

    dataset_page
)


# 01 - Page Configuration

st.set_page_config(

    page_title="HAR Intelligence",

    page_icon="📊",

    layout="wide",

    initial_sidebar_state="expanded"
)


# 02 - Model Initialization

try:

    model = load_model()

    metadata = load_metadata()

    validate_model()

except Exception as error:

    st.error(
        f"Model initialization error: {error}"
    )

    st.stop()


# 03 - Sidebar Navigation

with st.sidebar:

    st.title("HAR Intelligence")

    st.caption(
        "Machine Learning Research Platform"
    )

    st.divider()

    page = st.radio(

        "WORKSPACE",

        [

            "Overview",

            "Activity Prediction",

            "Model Comparison",

            "Experimental Analysis",

            "Dataset Explorer"
        ]
    )

    st.divider()

    st.success("Model Ready")

    st.markdown("### Model Information")

    st.write("Algorithm: RBF SVM")

    st.write("Kernel: RBF")

    st.write("C: 10")

    st.write("Gamma: 0.01")

    st.write("Features: 561")

    st.write("Activities: 6")

    st.divider()

    st.metric(

        "Independent Test Accuracy",

        f"{metadata['test_metrics']['accuracy']:.2%}"
    )

    st.caption(
        "Machine Learning Course Project"
    )

    st.caption(
        "UCI HAR Dataset"
    )


# 04 - Page Routing

pages = {

    "Overview": overview_page,

    "Activity Prediction": prediction_page,

    "Model Comparison": model_comparison_page,

    "Experimental Analysis": experimental_analysis_page,

    "Dataset Explorer": dataset_page
}

pages[page]()