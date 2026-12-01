# ==================================================
# HAR INTELLIGENCE
# Model, Data and Prediction Utilities
# ==================================================

from pathlib import Path
import sys
import json
import time

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# 01 - Proje dosya yolları

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


# 02 - Aktivite sınıfları

CLASS_NAMES = {
    0: "WALKING",
    1: "WALKING_UPSTAIRS",
    2: "WALKING_DOWNSTAIRS",
    3: "SITTING",
    4: "STANDING",
    5: "LAYING"
}

ACTIVITY_LABELS_TR = {
    0: "Yürüme",
    1: "Merdiven Çıkma",
    2: "Merdiven İnme",
    3: "Oturma",
    4: "Ayakta Durma",
    5: "Yatma"
}

ACTIVITY_ICONS = {
    0: "🚶",
    1: "⬆️",
    2: "⬇️",
    3: "🪑",
    4: "🧍",
    5: "🛏️"
}


# 03 - Eğitilmiş modelin yüklenmesi

@st.cache_resource
def load_model():

    model_path = MODELS_DIR / "final_model.joblib"

    if not model_path.exists():

        raise FileNotFoundError(
            "Nihai model dosyası bulunamadı."
        )

    return joblib.load(model_path)


# 04 - Model bilgilerinin yüklenmesi

@st.cache_data
def load_metadata():

    metadata_path = (
        MODELS_DIR / "final_model_metadata.json"
    )

    with open(
        metadata_path,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    return metadata


# 05 - Eğitim verilerinin yüklenmesi

@st.cache_data
def load_train_data():

    X_train = pd.read_pickle(
        PROCESSED_DIR / "X_train.pkl"
    )

    y_train = pd.read_pickle(
        PROCESSED_DIR / "y_train.pkl"
    ) - 1

    subjects = pd.read_pickle(
        PROCESSED_DIR / "subject_train.pkl"
    )

    return X_train, y_train, subjects


# 06 - Test verilerinin yüklenmesi

@st.cache_data
def load_test_data():

    X_test = pd.read_pickle(
        PROCESSED_DIR / "X_test.pkl"
    )

    y_test = pd.read_pickle(
        PROCESSED_DIR / "y_test.pkl"
    ) - 1

    subjects = pd.read_pickle(
        PROCESSED_DIR / "subject_test.pkl"
    )

    return X_test, y_test, subjects


# 07 - Deney sonuçlarının yüklenmesi

@st.cache_data
def load_result(filename):

    file_path = RESULTS_DIR / filename

    if not file_path.exists():

        raise FileNotFoundError(
            f"Sonuç dosyası bulunamadı: {filename}"
        )

    return pd.read_csv(file_path)


# 08 - Modelin doğrulanması

def validate_model():

    model = load_model()
    metadata = load_metadata()

    classifier = model.named_steps["model"]

    expected_features = metadata["input_features"]

    if classifier.n_features_in_ != expected_features:

        raise ValueError(
            "Model öznitelik sayısı uyuşmuyor."
        )

    if not np.array_equal(
        classifier.classes_,
        np.arange(6)
    ):

        raise ValueError(
            "Model sınıf etiketleri uyuşmuyor."
        )

    if not (
        classifier.kernel == "rbf"
        and classifier.C == 10
        and classifier.gamma == 0.01
    ):

        raise ValueError(
            "Model hiperparametreleri uyuşmuyor."
        )

    return True


# 09 - Kullanıcı girdisinin doğrulanması

def validate_input(data):

    metadata = load_metadata()

    expected_columns = metadata["feature_names"]

    if not isinstance(data, pd.DataFrame):

        raise TypeError(
            "Girdi Pandas DataFrame olmalıdır."
        )

    if data.empty:

        raise ValueError(
            "Yüklenen veri boş."
        )

    if data.columns.duplicated().any():

        raise ValueError(
            "Tekrarlanan sütun isimleri mevcut."
        )

    missing_columns = [

        column for column in expected_columns

        if column not in data.columns
    ]

    extra_columns = [

        column for column in data.columns

        if column not in expected_columns
    ]

    if missing_columns or extra_columns:

        raise ValueError(

            f"Eksik sütun sayısı: "
            f"{len(missing_columns)}. "

            f"Fazladan sütun sayısı: "
            f"{len(extra_columns)}. "

            "Model 561 öznitelik beklemektedir."
        )

    # Özniteliklerin eğitimdeki sıraya getirilmesi

    validated_data = data[
        expected_columns
    ].copy()

    # Sayısal veri tipinin doğrulanması

    validated_data = validated_data.apply(
        pd.to_numeric,
        errors="raise"
    )

    # Eksik değer kontrolü

    if validated_data.isna().any().any():

        raise ValueError(
            "Veri içerisinde eksik değer bulunuyor."
        )

    # Sonsuz değer kontrolü

    if not np.isfinite(
        validated_data.to_numpy()
    ).all():

        raise ValueError(
            "Veri içerisinde sonsuz değer bulunuyor."
        )

    # UCI HAR normalizasyon aralığının kontrolü

    values = validated_data.to_numpy()

    tolerance = 1e-6

    if (
        (values < -1 - tolerance).any()
        or (values > 1 + tolerance).any()
    ):

        raise ValueError(
            "Öznitelik değerleri beklenen "
            "[-1, 1] aralığının dışında."
        )

    return validated_data


# 10 - Aktivite tahmini

def predict_activity(data):

    model = load_model()

    validated_data = validate_input(data)

    start_time = time.perf_counter()

    predictions = model.predict(
        validated_data
    )

    prediction_time = (
        time.perf_counter() - start_time
    )

    decision_scores = model.decision_function(
        validated_data
    )

    return {

        "predictions": predictions,

        "decision_scores": decision_scores,

        "prediction_time_ms": (
            prediction_time * 1000
        ),

        "sample_count": len(validated_data)
    }


# 11 - Tahmin sonuçlarının tabloya dönüştürülmesi

def create_prediction_table(predictions):

    results = pd.DataFrame({

        "Sample_ID": np.arange(
            1,
            len(predictions) + 1
        ),

        "Predicted_Label": predictions,

        "Predicted_Activity": [

            CLASS_NAMES[int(label)]

            for label in predictions
        ],

        "Activity_TR": [

            ACTIVITY_LABELS_TR[int(label)]

            for label in predictions
        ]
    })

    return results


# 12 - Grafik dosyalarının gösterilmesi

def show_figure(filename, caption=None):

    image_path = FIGURES_DIR / filename

    if image_path.exists():

        st.image(
            str(image_path),
            caption=caption,
            width="stretch"
        )

    else:

        st.warning(
            f"Grafik dosyası bulunamadı: {filename}"
        )