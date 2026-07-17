"""
Aplikasi Dashboard Interaktif GLCM (Gray-Level Co-occurrence Matrix).
Didesain sebagai Alat Peraga Kuliah (Teaching Tool) & Klasifikasi Tekstur.

Penulis: Senior Computer Vision Engineer & Data Science Educator
Lisensi: Open Source untuk Kebutuhan Akademik
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from skimage.feature import graycomatrix, graycoprops
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from typing import Tuple, Dict, List, Any

# ==========================================
# CONSTANTS & CONFIGURATIONS
# ==========================================
ANGLE_MAPPING: Dict[str, float] = {
    "0° (Horizontal)": 0.0,
    "45° (Diagonal Kanan-Bawah)": np.pi / 4,
    "90° (Vertikal)": np.pi / 2,
    "135° (Diagonal Kiri-Bawah)": 3 * np.pi / 4
}

ANGLE_SHIFTS: Dict[str, str] = {
    "0° (Horizontal)": "Δx = +d, Δy = 0",
    "45° (Diagonal Kanan-Bawah)": "Δx = +d, Δy = +d",
    "90° (Vertikal)": "Δx = 0, Δy = +d",
    "135° (Diagonal Kiri-Bawah)": "Δx = -d, Δy = +d"
}

GLCM_PROPERTIES: List[str] = [
    "contrast", "dissimilarity", "homogeneity", "ASM", "energy", "correlation"
]

st.set_page_config(
    page_title="GLCM Edu-Dashboard & Classifier",
    page_icon="",
    layout="wide"
)

# ==========================================
# CORE ENGINE: MATEMATIKA & SIMULASI GLCM
# ==========================================

def generate_sandbox_matrix(matrix_type: str, levels: int) -> np.ndarray:
    """Menghasilkan matriks buatan kecil untuk simulasi mahasiswa."""
    if matrix_type == "Garis Horizontal (4x4)":
        return np.array([
            [0, 0, 2, 2],
            [0, 0, 2, 2],
            [1, 1, 3, 3],
            [1, 1, 3, 3]
        ], dtype=np.uint8) % levels
    elif matrix_type == "Pola Catur (4x4)":
        return np.array([
            [0, 2, 0, 2],
            [2, 0, 2, 0],
            [0, 2, 0, 2],
            [2, 0, 2, 0]
        ], dtype=np.uint8) % levels
    else:
        np.random.seed(42)
        return np.random.randint(0, levels, size=(8, 8), dtype=np.uint8)


def quantize_image(image_np: np.ndarray, levels: int) -> np.ndarray:
    """Melakukan kuantisasi level keabuan gambar ke range [0, levels-1]."""
    if image_np.max() == image_np.min():
        return np.zeros_like(image_np, dtype=np.uint8)
    quantized = (image_np / 256.0 * levels).astype(np.uint8)
    return np.clip(quantized, 0, levels - 1)


def compute_single_glcm(
    matrix: np.ndarray, 
    distance: int, 
    angle_rad: float, 
    levels: int, 
    normed: bool = False
) -> np.ndarray:
    """Menghitung matriks GLCM tunggal."""
    glcm = graycomatrix(
        matrix, 
        distances=[distance], 
        angles=[angle_rad], 
        levels=levels, 
        symmetric=False, 
        normed=normed
    )
    return glcm[:, :, 0, 0]

# ==========================================
# MACHINE LEARNING PIPELINE & CACHED TRAINING
# ==========================================

@st.cache_data
def generate_synthetic_texture_dataset(num_samples: int = 40, img_size: int = 64) -> Tuple[List[np.ndarray], List[str]]:
    """Generasi otomatis dataset tekstur prosedural akademik."""
    images: List[np.ndarray] = []
    labels: List[str] = []
    x, y = np.meshgrid(np.linspace(0, 10, img_size), np.linspace(0, 10, img_size))
    
    for i in range(num_samples):
        # Kelas 1: Bergaris
        seed_shift = i * 0.1
        wave = np.sin(x + seed_shift) * 127 + 128
        images.append(wave.astype(np.uint8))
        labels.append("Tekstur_Bergaris")
        
        # Kelas 2: Granular
        np.random.seed(i + 100)
        noise = np.random.randint(0, 256, size=(img_size, img_size), dtype=np.uint8)
        images.append(noise)
        labels.append("Tekstur_Granular")
        
        # Kelas 3: Blok
        block = (np.kron(np.random.randint(0, 4, size=(4, 4)), np.ones((img_size//4, img_size//4))) * 64).astype(np.uint8)
        images.append(block)
        labels.append("Tekstur_Blok")
        
    return images, labels


@st.cache_resource
def train_texture_classifier(quantization_level: int, selected_distance: int, selected_angles: List[str]) -> Tuple[RandomForestClassifier, List[str], pd.DataFrame, List[str]]:
    """
    Fungsi cerdas untuk mengekstrak fitur dan melatih model di background.
    Di-cache agar performa dashboard tetap responsif dan instan.
    """
    raw_imgs, raw_labels = generate_synthetic_texture_dataset()
    angles_rad_list = [ANGLE_MAPPING[name] for name in selected_angles]
    
    all_extracted_features = []
    for img in raw_imgs:
        q_img = quantize_image(img, quantization_level)
        df_single = get_all_features(q_img, [selected_distance], angles_rad_list, quantization_level)
        
        feature_vector = {}
        for _, row in df_single.iterrows():
            ang = row['Sudut']
            for prop in GLCM_PROPERTIES:
                feature_vector[f"{prop.capitalize()}_{ang}"] = row[prop.capitalize()]
        all_extracted_features.append(feature_vector)
        
    df_dataset = pd.DataFrame(all_extracted_features)
    feature_columns = list(df_dataset.columns)
    
    # Train Model
    X = df_dataset
    y = raw_labels
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X, y)
    
    return clf, feature_columns, df_dataset, raw_labels

# ==========================================
# VISUALIZATIONS & FEATURE EXTRACTION
# ==========================================

def plot_heatmap(matrix: np.ndarray, title: str) -> plt.Figure:
    """Membuat visualisasi heatmap matriks GLCM."""
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    sns.heatmap(
        matrix, 
        annot=True if matrix.shape[0] <= 8 else False, 
        fmt="d" if matrix.dtype == np.uint8 or matrix.dtype == np.int64 else ".2f",
        cmap="YlGnBu", cbar=True, ax=ax
    )
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.set_xlabel("Piksel Tetangga (j)", fontsize=8)
    ax.set_ylabel("Piksel Acuan (i)", fontsize=8)
    plt.tight_layout()
    return fig


def get_all_features(matrix_np: np.ndarray, distances: List[int], angles_rad: List[float], levels: int) -> pd.DataFrame:
    """Mengekstrak 6 fitur utama GLCM ke bentuk DataFrame."""
    glcm_full = graycomatrix(matrix_np, distances=distances, angles=angles_rad, levels=levels, symmetric=True, normed=True)
    records = []
    for d_idx, d in enumerate(distances):
        for a_idx, a_rad in enumerate(angles_rad):
            angle_name = [k for k, v in ANGLE_MAPPING.items() if np.isclose(v, a_rad)][0]
            row_data = {"Jarak": d, "Sudut": angle_name.split()[0]}
            for prop in GLCM_PROPERTIES:
                val = graycoprops(glcm_full, prop)[d_idx, a_idx]
                row_data[prop.capitalize()] = round(float(val), 4)
            records.append(row_data)
    return pd.DataFrame(records)

# ==========================================
# MAIN APPLICATION
# ==========================================

def main() -> None:
    st.title("EduGLCM: Interactive Dashboard & Texture Classifier")
    st.markdown("Alat peraga perkuliahan komputer visi: Menjembatani teori matriks ko-okurensi ke machine learning.")
    st.write("---")
    
    st.sidebar.header("Panel Kontrol Utama")
    app_mode = st.sidebar.selectbox("Pilih Mode Aplikasi:", ["1. GLCM Mathematics Sandbox (Teori)", "2. Texture Classification Pipeline (Praktik)"])
    
    st.sidebar.subheader("Parameter Spasial GLCM")
    selected_distance = st.sidebar.slider("Jarak Piksel (d):", min_value=1, max_value=5, value=1)
    selected_angle_names = st.sidebar.multiselect("Pilih Arah Sudut (θ):", options=list(ANGLE_MAPPING.keys()), default=["0° (Horizontal)", "90° (Vertikal)"])
    
    if not selected_angle_names:
        st.sidebar.warning("Mohon pilih minimal satu sudut arah!")
        return

    # ------------------------------------------
    # MODE 1: MATHEMATICS SANDBOX
    # ------------------------------------------
    if "1. GLCM" in app_mode:
        st.header("Mode 1: GLCM Mathematics Sandbox")
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Pengaturan Matriks Toy")
            sandbox_type = st.selectbox("Jenis Pola Citra Simulasi:", ["Garis Horizontal (4x4)", "Pola Catur (4x4)", "Acak / Random Noise (8x8)"])
            gray_levels = st.selectbox("Jumlah Tingkat Keabuan (Ng):", [4, 8], index=0)
            
            toy_matrix = generate_sandbox_matrix(sandbox_type, gray_levels)
            st.write("**Matriks Citra Asli ($I$):**")
            st.dataframe(pd.DataFrame(toy_matrix))
            
            st.info("**Informasi Translasi Vektor Spasial:**")
            for angle_name in selected_angle_names:
                st.write(f"**{angle_name.split()[0]}**: `{ANGLE_SHIFTS[angle_name]}`")

        with col2:
            st.subheader("Hasil Kalkulasi GLCM")
            tabs = st.tabs(["Raw Matrix (Belum Dinormalisasi)", "Probability Matrix (Normalized)"])
            
            for angle_name in selected_angle_names:
                rad = ANGLE_MAPPING[angle_name]
                with tabs[0]:
                    st.write(f"#### Raw GLCM ({angle_name.split()[0]})")
                    raw_glcm = compute_single_glcm(toy_matrix, selected_distance, rad, gray_levels, normed=False)
                    fig_raw = plot_heatmap(raw_glcm, f"Raw GLCM (d={selected_distance}, θ={angle_name.split()[0]})")
                    st.pyplot(fig_raw)
                    plt.close(fig_raw)
                with tabs[1]:
                    st.write(f"#### Normalized GLCM ({angle_name.split()[0]})")
                    norm_glcm = compute_single_glcm(toy_matrix, selected_distance, rad, gray_levels, normed=True)
                    fig_norm = plot_heatmap(norm_glcm, f"Probabilitas GLCM (d={selected_distance}, θ={angle_name.split()[0]})")
                    st.pyplot(fig_norm)
                    plt.close(fig_norm)
                    
        st.write("---")
        st.subheader("Fitur Tekstur Hasil Ekstraksi (Toy Matrix)")
        rad_list = [ANGLE_MAPPING[name] for name in selected_angle_names]
        df_features = get_all_features(toy_matrix, [selected_distance], rad_list, gray_levels)
        st.dataframe(df_features, use_container_width=True)

    # ------------------------------------------
    # MODE 2: CLASSIFICATION PIPELINE
    # ------------------------------------------
    else:
        st.header("Mode 2: Texture Classification Pipeline")
        data_source = st.radio("Pilih Sumber Data Citra:", ["Gunakan Dataset Prosedural Akademik", "Unggah Citra Mandiri (.jpg/.png)"])
        quantization_level = st.select_slider("Kuantisasi Level Warna Citra:", options=[8, 16, 32, 64], value=16)
        
        # Pemicu background training otomatis agar model selalu siap pakai
        with st.spinner("Mengoptimasikan model pengenal tekstur di background..."):
            clf, feature_columns, df_dataset, raw_labels = train_texture_classifier(
                quantization_level, selected_distance, selected_angle_names
            )
        
        if data_source == "Gunakan Dataset Prosedural Akademik":
            st.subheader("Performa Klasifikasi Model")
            
            try:
                raw_imgs, _ = generate_synthetic_texture_dataset()
                sample_cols = st.columns(3)
                classes_unique = list(set(raw_labels))
                for idx, cls_name in enumerate(classes_unique):
                    cls_idx = raw_labels.index(cls_name)
                    with sample_cols[idx]:
                        st.image(raw_imgs[cls_idx], caption=f"Kelas: {cls_name}", width=130)
                
                st.write("**Dataframe Fitur Historis Hasil Training:**")
                st.dataframe(df_dataset.head(5), use_container_width=True)
                
                # Split untuk evaluasi tampilan visual saja
                X_train, X_test, y_train, y_test = train_test_split(
                    df_dataset, raw_labels, test_size=0.3, random_state=42, stratify=raw_labels
                )
                eval_clf = RandomForestClassifier(n_estimators=50, random_state=42)
                eval_clf.fit(X_train, y_train)
                y_pred = eval_clf.predict(X_test)
                
                eval_col1, eval_col2 = st.columns(2)
                with eval_col1:
                    st.write("**Classification Report:**")
                    st.dataframe(pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).transpose().round(3))
                with eval_col2:
                    st.write("**Confusion Matrix Heatmap:**")
                    cm = confusion_matrix(y_test, y_pred, labels=eval_clf.classes_)
                    fig_cm, ax_cm = plt.subplots(figsize=(4, 2.8))
                    sns.heatmap(cm, annot=True, fmt="d", xticklabels=eval_clf.classes_, yticklabels=eval_clf.classes_, cmap="Blues", ax=ax_cm, cbar=False)
                    plt.xticks(rotation=20)
                    plt.tight_layout()
                    st.pyplot(fig_cm)
                    plt.close(fig_cm)
                    
            except Exception as e:
                st.error(f"Terjadi kesalahan visualisasi performa: {str(e)}")
                
        else:
            st.subheader("Analisis & Prediksi Gambar Mandiri")
            uploaded_file = st.file_uploader("Unggah berkas citra Anda:", type=["png", "jpg", "jpeg"])
            
            if uploaded_file is not None:
                try:
                    img_raw = Image.open(uploaded_file).convert("L")
                    img_np = np.array(img_raw)
                    q_img_uploaded = quantize_image(img_np, quantization_level)
                    
                    col_img1, col_img2 = st.columns(2)
                    with col_img1:
                        st.write("**Citra Grayscale Asli:**")
                        st.image(img_np, width=250)
                    with col_img2:
                        st.write(f"**Hasil Kuantisasi ({quantization_level} Level):**")
                        st.image((q_img_uploaded * (255 // quantization_level)), width=250)
                    
                    # 1. Ekstraksi Fitur Citra yang Diunggah
                    angles_rad_list = [ANGLE_MAPPING[name] for name in selected_angle_names]
                    df_up_features = get_all_features(q_img_uploaded, [selected_distance], angles_rad_list, quantization_level)
                    
                    # 2. Reshaping ke Vektor Baris Tunggal agar Sesuai Format Training
                    feature_vector_up = {}
                    for _, row in df_up_features.iterrows():
                        ang = row['Sudut']
                        for prop in GLCM_PROPERTIES:
                            feature_vector_up[f"{prop.capitalize()}_{ang}"] = row[prop.capitalize()]
                    
                    df_predict_input = pd.DataFrame([feature_vector_up])
                    # Memastikan urutan kolom input prediksi presisi dengan model training
                    df_predict_input = df_predict_input.reindex(columns=feature_columns, fill_value=0)
                    
                    # 3. Eksekusi Prediksi Kelas Objek
                    predicted_class = clf.predict(df_predict_input)[0]
                    predicted_proba = clf.predict_proba(df_predict_input)[0]
                    max_proba = round(np.max(predicted_proba) * 100, 2)
                    
                    # Tampilkan Hasil Prediksi dengan Banner Sukses
                    st.write("---")
                    st.subheader("Hasil Inferensi Model Klasifikasi")
                    st.success(f"**Hasil Prediksi Kelas Objek:** `{predicted_class}` (Confidence Score: `{max_proba}%`)")
                    
                    # Tampilkan Detail Analisis GLCM di bawahnya
                    st.write("---")
                    st.subheader("Analisis Distribusi Matriks Spasial Gambar")
                    uploaded_tabs = st.tabs([name.split()[0] for name in selected_angle_names])
                    for i, name in enumerate(selected_angle_names):
                        with uploaded_tabs[i]:
                            rad = ANGLE_MAPPING[name]
                            norm_glcm_up = compute_single_glcm(q_img_uploaded, selected_distance, rad, quantization_level, normed=True)
                            fig_up = plot_heatmap(norm_glcm_up, f"Propabilitas GLCM Sudut {name.split()[0]}")
                            st.pyplot(fig_up)
                            plt.close(fig_up)
                            
                    st.write("**Vektor Fitur Hasil Ekstraksi Gambar Mandiri:**")
                    st.dataframe(df_up_features, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Gagal memproses prediksi gambar mandiri. Detail Error: {str(e)}")
            else:
                st.info("Silakan unggah file gambar (.png/.jpg) di atas untuk melihat bagaimana model menebak kelas objeknya.")

if __name__ == "__main__":
    main()