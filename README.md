# HAR Intelligence

### Human Activity Recognition Using Machine Learning

A comprehensive machine learning research project and interactive web application for classifying human activities using smartphone sensor features.

## Project Overview

This project investigates the performance of machine learning algorithms using the UCI Human Activity Recognition dataset, with a particular focus on data leakage prevention, subject-based validation, feature selection, hyperparameter optimization, and model generalization.

## Dataset

| Property | Value |
|---|---:|
| Total Samples | 10,299 |
| Participants | 30 |
| Input Features | 561 |
| Activity Classes | 6 |
| Training Samples | 7,352 |
| Training Participants | 21 |
| Independent Test Samples | 2,947 |
| Test Participants | 9 |

### Supported Activities

- Walking
- Walking Upstairs
- Walking Downstairs
- Sitting
- Standing
- Laying

## Research Methodology

- Data loading and data quality assessment
- Exploratory data analysis
- Feature scaling experiments
- Data leakage analysis
- 10-fold StratifiedGroupKFold cross-validation
- Comparison of 10 machine learning algorithms and a Dummy baseline
- Overfitting analysis and learning curves
- Feature selection and dimensionality reduction
- Hyperparameter optimization using GridSearchCV
- Independent test evaluation
- Class-based and participant-based error analysis

## Machine Learning Algorithms

1. K-Nearest Neighbors
2. Gaussian Naive Bayes
3. Linear Support Vector Machine
4. RBF Support Vector Machine
5. Random Forest
6. Multilayer Perceptron
7. XGBoost
8. Logistic Regression
9. Decision Tree
10. Extra Trees
11. Dummy Classifier (Baseline)

## Final Model

The optimized RBF Support Vector Machine was selected as the final classification model.

| Parameter | Value |
|---|---|
| Algorithm | Support Vector Machine |
| Kernel | RBF |
| C | 10 |
| Gamma | 0.01 |
| Input Features | 561 |
| CV Macro F1 | 0.9465 |
| Random State (CV) | 42 |

## Independent Test Results

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 96.20% |
| Macro Precision | 96.37% |
| Macro Recall | 96.06% |
| Macro F1 Score | 96.15% |
| Matthews Correlation Coefficient | 0.9546 |
| Macro ROC-AUC | 0.9947 |
| Macro Average Precision | 0.9851 |
| Correct Predictions | 2,835 |
| Incorrect Predictions | 112 |

## Web Application

The interactive Streamlit application provides five research modules:

### Overview

Research objectives, dataset information, final model configuration, and independent test performance.

### Activity Prediction

- Individual activity prediction
- Selection by sample index or activity class
- Batch CSV prediction
- Balanced example dataset
- Input validation
- SVM decision score visualization
- Prediction time measurement
- Downloadable prediction results

### Model Comparison

Interactive comparison of baseline and optimized machine learning models using five evaluation metrics.

### Experimental Analysis

Visualization of scientific experiments, feature scaling, data leakage, overfitting, feature selection, hyperparameter optimization, and independent test results.

### Dataset Explorer

Interactive exploration of training and test data, activity distributions, participant distributions, feature statistics, and dataset previews.

## Project Structure

| Directory | Description |
|---|---|
| app/ | Modular Streamlit application |
| app/views/ | Individual application modules |
| data/ | Original and processed datasets |
| notebooks/ | Machine learning research notebooks |
| src/ | Reusable preprocessing components |
| models/ | Trained machine learning models |
| results/ | Experimental results and performance tables |
| figures/ | Scientific visualizations |
| report/ | Academic research report |

## Technologies

- Python
- Scikit-learn
- Pandas
- NumPy
- SciPy
- XGBoost
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook
- Streamlit

## Local Installation

Python 3.12 is recommended.

Install application dependencies:

`python -m pip install -r requirements.txt`

Run the Streamlit application:

`python -m streamlit run app/app.py`

Open the application at:

http://localhost:8501

## Research Environment

To reproduce the complete machine learning experiments, install the research dependencies:

`python -m pip install -r requirements-research.txt`

Execute the research notebooks in numerical order.

## Limitations

- The application requires 561 precomputed smartphone sensor features.
- Raw smartphone sensor signals are not directly supported.
- SVM decision scores are not calibrated probabilities.
- Independent test evaluation is limited to nine participants from the original UCI HAR dataset.
- Cross-validation results used for model selection may contain selection optimism.

## Dataset Reference

Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L.

Human Activity Recognition Using Smartphones.

UCI Machine Learning Repository.

https://doi.org/10.24432/C54S4K

Dataset source:

https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

Processed feature files are derived from the original UCI HAR dataset.

## Project Purpose

Developed as an academic machine learning research project focusing on classification performance, experimental methodology, model generalization, and practical model deployment.
## Dataset License

The UCI Human Activity Recognition Using Smartphones
dataset is licensed under CC BY 4.0.

https://creativecommons.org/licenses/by/4.0/

Original dataset:
https://doi.org/10.24432/C54S4K

The processed dataset includes renamed feature columns
and conversion to Pandas pickle files.
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://har-intelligence.streamlit.app/)