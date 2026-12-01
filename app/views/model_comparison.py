import streamlit as st

from utils import load_result, show_figure


def display_model_results(data, metric):

    mean = f"{metric}_mean"
    std = f"{metric}_std"

    ranked = data.sort_values(
        mean,
        ascending=False
    )

    st.bar_chart(
        ranked.set_index("Model")[mean]
    )

    st.dataframe(
        ranked[["Model", mean, std]].round(4),
        hide_index=True,
        width="stretch"
    )


def model_comparison_page():

    st.title("Model Comparison")
    st.caption("10-Fold Subject-Based Cross Validation")

    metrics = {
        "Accuracy": "accuracy",
        "Macro Precision": "precision_macro",
        "Macro Recall": "recall_macro",
        "Macro F1": "f1_macro",
        "MCC": "mcc"
    }

    selected = st.selectbox(
        "Performance Metric",
        list(metrics),
        index=3
    )

    metric = metrics[selected]

    st.header("Baseline Models")

    baseline = load_result("model_ranking.csv")

    display_model_results(baseline, metric)

    st.divider()
    st.header("Optimized Models")

    optimized = load_result(
        "optimized_model_ranking.csv"
    )

    display_model_results(optimized, metric)

    st.divider()
    st.header("Optimization Impact")

    show_figure("optimization_comparison.png")

    st.header("Academic Performance Table")

    academic = load_result(
        "optimized_academic_table.csv"
    )

    st.dataframe(
        academic,
        hide_index=True,
        width="stretch"
    )

    st.download_button(
        "Download Performance Table",
        academic.to_csv(index=False),
        file_name="model_performance.csv",
        mime="text/csv"
    )

    st.caption(
        "CV optimization results may contain "
        "model selection optimism."
    )