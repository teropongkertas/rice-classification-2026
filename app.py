import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

# ==================================
# KONFIGURASI
# ==================================

st.set_page_config(
    page_title="Rice Classification",
    page_icon="🌾",
    layout="wide"
)

# ==================================
# LOAD DATA DAN MODEL
# ==================================

@st.cache_data
def load_data():
    return pd.read_csv("rice.csv")

@st.cache_resource
def load_model():
    return joblib.load("models/best_model.pkl")

@st.cache_resource
def load_features():
    return joblib.load("models/feature_names.pkl")

df = load_data()
model = load_model()
features = load_features()

# ==================================
# SIDEBAR
# ==================================

st.sidebar.title("🌾 Rice Classification")

menu = st.sidebar.radio(
    "Navigasi",
    [
        "Home",
        "EDA",
        "Prediction",
        "Model Evaluation"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Rice Classification Project")

# ==================================
# HOME
# ==================================

if menu == "Home":

    st.title("🌾 Rice Classification")
    st.subheader("Sistem Klasifikasi Jenis Beras")

    st.write(
        "Aplikasi ini menggunakan Machine Learning "
        "untuk mengklasifikasikan jenis beras berdasarkan "
        "karakteristik fisik beras."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Dataset", f"{len(df):,}")
    col2.metric("Jumlah Fitur", len(features))
    col3.metric("Jumlah Kelas", df["Class"].nunique())

    st.markdown("---")

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Model yang Digunakan")

    st.write("""
    - K-Nearest Neighbors (KNN)
    - Random Forest

    Berdasarkan hasil evaluasi, Random Forest dipilih
    sebagai model terbaik dengan Accuracy sebesar 99,23%.
    """)

# ==================================
# EDA
# ==================================

elif menu == "EDA":

    st.title("📊 Exploratory Data Analysis")

    st.write(
        "Halaman ini digunakan untuk memahami "
        "karakteristik dataset Rice Classification."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Jumlah Baris", f"{df.shape[0]:,}")
    col2.metric("Jumlah Kolom", df.shape[1])
    col3.metric("Data Kosong", int(df.isnull().sum().sum()))

    st.markdown("---")

    st.subheader("Distribusi Kelas Beras")

    fig, ax = plt.subplots()

    sns.countplot(
        data=df,
        x="Class",
        ax=ax
    )

    ax.set_xlabel("Class")
    ax.set_ylabel("Jumlah Data")
    ax.set_title("Distribusi Kelas Beras")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Distribusi Atribut")

    selected_feature = st.selectbox(
        "Pilih atribut",
        features
    )

    fig, ax = plt.subplots()

    sns.histplot(
        data=df,
        x=selected_feature,
        hue="Class",
        kde=True,
        ax=ax
    )

    ax.set_title(f"Distribusi {selected_feature}")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        df[features].corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Dataset")

    st.dataframe(df, use_container_width=True)

# ==================================
# PREDICTION
# ==================================

elif menu == "Prediction":

    st.title("🔍 Rice Classification Prediction")

    st.write(
        "Masukkan karakteristik fisik beras "
        "untuk mengetahui hasil klasifikasinya."
    )

    input_data = {}

    col1, col2 = st.columns(2)

    for i, feature in enumerate(features):

        minimum = float(df[feature].min())
        maximum = float(df[feature].max())
        median = float(df[feature].median())

        with (col1 if i % 2 == 0 else col2):

            input_data[feature] = st.number_input(
                feature,
                min_value=minimum,
                max_value=maximum,
                value=median
            )

    if st.button("Prediksi Jenis Beras", use_container_width=True):

        input_df = pd.DataFrame(
            [input_data],
            columns=features
        )

        prediction = model.predict(input_df)[0]

        st.success("Prediksi berhasil dilakukan!")

        st.subheader("Hasil Prediksi")

        st.metric(
            "Hasil Klasifikasi",
            f"Class {prediction}"
        )

        st.info(
            "Prediksi menunjukkan kelas beras berdasarkan "
            "karakteristik fisik yang dimasukkan."
        )

# ==================================
# MODEL EVALUATION
# ==================================

elif menu == "Model Evaluation":

    st.title("📈 Model Evaluation")

    results = pd.read_csv("model_comparison.csv")

    st.subheader("Perbandingan Model")

    st.dataframe(
        results.style.format({
            "Accuracy": "{:.4%}",
            "Precision": "{:.4%}",
            "Recall": "{:.4%}",
            "F1-Score": "{:.4%}"
        }),
        use_container_width=True
    )

    st.subheader("Perbandingan Accuracy")

    fig, ax = plt.subplots()

    sns.barplot(
        data=results,
        x="Model",
        y="Accuracy",
        ax=ax
    )

    ax.set_ylim(0.98, 1.0)
    ax.set_title("Accuracy Comparison")

    st.pyplot(fig)
    plt.close(fig)

    st.success(
        "Model terbaik: Random Forest "
        "dengan Accuracy 99,23%."
    )

    st.subheader("Confusion Matrix - Random Forest")

    X = df.drop(columns=["id", "Class"])
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots()

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Class 0", "Class 1"],
        yticklabels=["Class 0", "Class 1"],
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True
    )

    st.dataframe(
        pd.DataFrame(report).transpose(),
        use_container_width=True
    )