import streamlit as st

from utils import load_result, show_figure


EXPERIMENTS = {

    "Data Quality": {
        "tables": [
            "data_quality_report.csv"
        ],
        "figures": []
    },

    "Feature Scaling": {
        "tables": [
            "scaling_experiment_results.csv"
        ],
        "figures": []
    },

    "Data Leakage": {
        "tables": [
            "data_leakage_results.csv",
            "data_leakage_effects.csv"
        ],
        "figures": []
    },

    "Overfitting and Learning Curves": {
        "tables": [
            "decision_tree_depth_experiment.csv",
            "knn_neighbor_experiment.csv",
            "learning_curve_summary.csv"
        ],
        "figures": []
    },

    "Feature Selection and PCA": {
        "tables": [
            "best_feature_models.csv",
            "efficient_feature_configurations.csv"
        ],
        "figures": [
            "feature_selection_heatmap.png",
            "feature_selection_f1_change.png",
            "feature_count_vs_performance.png"
        ]
    },

    "Hyperparameter Optimization": {
        "tables": [
            "optimization_comparison.csv",
            "optimized_model_sizes.csv"
        ],
        "figures": [
            "rbf_svm_hyperparameter_heatmap.png",
            "linear_model_hyperparameters.png",
            "optimization_comparison.png"
        ]
    },

    "Independent Test Evaluation": {
        "tables": [
            "final_test_metrics.csv",
            "cv_test_comparison.csv",
            "final_classification_report.csv"
        ],
        "figures": [
            "cv_test_comparison.png",
            "final_confusion_matrix.png",
            "final_confusion_matrix_normalized.png",
            "final_class_performance.png"
        ]
    },

    "ROC and Precision-Recall": {
        "tables": [
            "final_auc_ap_comparison.csv"
        ],
        "figures": [
            "final_roc_curve.png",
            "final_precision_recall_curve.png",
            "final_auc_ap_comparison.png"
        ]
    },

    "Subject and Error Analysis": {
        "tables": [
            "final_subject_performance.csv",
            "final_error_pairs.csv"
        ],
        "figures": [
            "final_subject_performance.png",
            "final_error_analysis.png"
        ]
    }
}


def experimental_analysis_page():

    st.title("Experimental Analysis")

    st.caption(
        "Scientific experiments and research findings"
    )

    selected = st.selectbox(
        "Select Experiment",
        list(EXPERIMENTS)
    )

    experiment = EXPERIMENTS[selected]

    st.header(selected)

    for filename in experiment["tables"]:

        title = (
            filename.replace(".csv", "")
            .replace("_", " ")
            .title()
        )

        with st.expander(title, expanded=True):

            try:

                table = load_result(filename)

                st.dataframe(
                    table,
                    hide_index=True,
                    width="stretch"
                )

                st.download_button(
                    "Download Results",
                    table.to_csv(index=False),
                    file_name=filename,
                    mime="text/csv",
                    key=f"download_{filename}"
                )

            except FileNotFoundError:

                st.warning(
                    f"File not found: {filename}"
                )

    for filename in experiment["figures"]:

        st.divider()

        show_figure(filename)