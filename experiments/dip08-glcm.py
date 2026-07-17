"""
Aplikasi Dashboard Interaktif GLCM (Gray-Level Co-occurrence Matrix).
Didesain sebagai Alat Peraga Kuliah (Teaching Tool) & Klasifikasi Tekstur.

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

# Set layout halaman Streamlit
st.set_page_config(
    page_title="GLCM Edu-Dashboard & Classifier",
    page_icon="🔬",
    layout="wide"
)

# ==========================================
# CORE ENGINE: MATEMATIKA & SIMULASI GLCM
# ==========================================

def generate_sandbox_matrix(matrix_type: str, levels: int) -> np.ndarray:
    """
    Menghasilkan matriks buatan (synthetic matrix) kecil untuk simulasi mahasiswa.
    
    Args:
        matrix_type (str): Tipe pola ('Horizontal Stripes', 'Diagonal', 'Random').
        levels (int): Tingkat keabuan maksimum (Kuantisasi).
        
    Returns:
        np.ndarray: Matriks 2D berukuran 4x4 atau 8x8.
    """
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
            [2, 0, 2, 0],
            [1, 1, 3, 3]
        ], dtype=np.uint8) % levels
    else:  # Random 8x8
        np.random.seed(42)
        return np.random.randint(0, levels, size=(8, 8), dtype=np.uint8)


def quantize_image(image_np: np.ndarray, levels: int) -> np.ndarray:
    """
    Melakukan kuantisasi level warna keabuan gambar menjadi range [0, levels-1].
    Membantu mereduksi kompleksitas ukuran dimensi matriks GLCM.
    
    Args:
        image_np (np.ndarray): Citra input berskala keabuan (0-255).
        levels (int): Jumlah level keabuan target (misal: 8, 16, 32).
        
    Returns:
        np.ndarray: Citra terkuantisasi dengan tipe data uint8.
    """
    if image_np.max() == image_np.min():
        return np.zeros_like(image_np, dtype=np.uint8)
    # Scaling linear ke range [0, levels - 1]
    quantized = (image_np / 256.0 * levels).astype(np.uint8)
    return np.clip(quantized, 0, levels - 1)


def compute_single_glcm(
    matrix: np.ndarray, 
    distance: int, 
    angle_rad: float, 
    levels: int, 
    normed: bool = False
) -> np.ndarray:
    """
    Menghitung matriks GLCM tunggal berdasarkan parameter spesifik.
    
    Args:
        matrix (np.ndarray): Matriks citra keabuan terkuantisasi.
        distance (int): Jarak spasial piksel (d).
        angle_rad (float): Sudut pergeseran dalam satuan radian.
        levels (int): Skala level warna (dimensi matriks output).
        normed (bool): Mengaktifkan normalisasi probabilitas [0, 1].
        
    Returns:
        np.ndarray: Matriks GLCM berdimensi (levels, levels).
    """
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
# MACHINE LEARNING PIPELINE DATASET GENERATOR
# ==========================================

@st.cache_data
def generate_synthetic_texture_dataset(
    num_samples: int = 40, 
    img_size: int = 64
) -> Tuple[List[np.ndarray], List[str]]:
    """
    Menghasilkan dataset tekstur sintetis secara prosedural via kode.
    Menghilangkan dependensi download eksternal agar skrip bersifat self-contained.
    
    Kelas 1: Tekstur Bergaris (Fabric-like / Sinusoidal Waves)
    Kelas 2: Tekstur Granular (Noise/Sand-like)
    Kelas 3: Tekstur Blok (Wood-grain/Blocky patterns)
    
    Returns:
        Tuple[List[np.ndarray], List[str]]: Kumpulan citra (list array) dan labelnya.
    """
    images: List[np.ndarray] = []
    labels: List[str] = []
    x, y = np.meshgrid(np.linspace(0, 10, img_size), np.linspace(0, 10, img_size))
    
    for i in range(num_samples):
        # Kelas 1: Horizontal/Vertical Waves
        seed_shift = i * 0.1
        wave = np.sin(x + seed_shift) * 127 + 128
        images.append(wave.astype(np.uint8))
        labels.append("Tekstur_Bergaris")
        
        # Kelas 2: Granular / Fine Noise
        np.random.seed(i + 100)
        noise = np.random.randint(0, 256, size=(img_size, img_size), dtype=np.uint8)
        images.append(noise)
        labels.append("Tekstur_Granular")
        
        # Kelas 3: Blocky / Cellular Structure
        block = (np.kron(np.random.randint(0, 4, size=(4, 4)), np.ones((img_size//4, img_size//4))) * 64).astype(np.uint8)
        images.append(block)
        labels.append("Tekstur_Blok")
        
    return images, labels

# ==========================================
# INTERFACE DESIGN & VISUALIZATIONS
# ==========================================

def plot_heatmap(matrix: np.ndarray, title: str) -> plt.Figure:
    """Membuat visualisasi heatmap yang informatif untuk matriks GLCM."""
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    sns.heatmap(
        matrix, 
        annot=True if matrix.shape[0] <= 8 else False, 
        fmt="d" if matrix.dtype == np.uint8 or matrix.dtype == np.int64 else ".2f",
        cmap="YlGnBu", 
        cbar=True, 
        ax=ax
    )
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.set_xlabel("Piksel Tetangga (j)", fontsize=8)
    ax.set_ylabel("Piksel Acuan (i)", fontsize=8)
    plt.tight_layout()
    return fig


def get_all_features(
    matrix_np: np.ndarray, 
    distances: List[int], 
    angles_rad: List[float], 
    levels: int
) -> pd.DataFrame:
    """Mengekstrak 6 fitur GLCM utama dan merangkumnya ke dalam Pandas DataFrame."""
    glcm_full = graycomatrix(
        matrix_np, 
        distances=distances, 
        angles=angles_rad, 
        levels=levels, 
        symmetric=True, 
        normed=True
    )
    
    records = []
    for d_idx, d in enumerate(distances):
        for a_idx, a_rad in enumerate(angles_rad):
            # Cari nama sudut asli berdasarkan radian
            angle_name = [k for k, v in ANGLE_MAPPING.items() if np.isclose(v, a_rad)][0]
            row_data = {"Jarak": d, "Sudut": angle_name.split()[0]}
            
            for prop in GLCM_PROPERTIES:
                val = graycoprops(glcm_full, prop)[d_idx, a_idx]
                row_data[prop.capitalize()] = round(float(val), 4)
            records.append(row_data)
            
    return pd.DataFrame(records)

# ==========================================
# APPLICATION ENTRYPOINT (MAIN)
# ==========================================

def main() -> None:
    st.title("EduGLCM: Interactive Dashboard & Texture Classifier")
    st.markdown(
        "Selamat datang di repositori alat peraga **GLCM (Gray-Level Co-occurrence Matrix)**. "
        "Aplikasi ini dirancang untuk menjembatani pemahaman teoretis matematika matriks ko-okurensi "
        "hingga implementasi hilir (*downstream*) pada pipeline Machine Learning."
    )
    st.write("---")
    
    # ------------------------------------------
    # SIDEBAR CONTROL PANEL
    # ------------------------------------------
    st.sidebar.header("Panel Kontrol Utama")
    app_mode = st.sidebar.selectbox(
        "Pilih Mode Aplikasi:",
        ["1. GLCM Mathematics Sandbox (Teori)", "2. Texture Classification Pipeline (Praktik)"]
    )
    
    st.sidebar.subheader("Parameter Spasial GLCM")
    selected_distance = st.sidebar.slider("Jarak Piksel (d):", min_value=1, max_value=5, value=1)
    
    selected_angle_names = st.sidebar.multiselect(
        "Pilih Arah Sudut (θ):",
        options=list(ANGLE_MAPPING.keys()),
        default=["0° (Horizontal)", "90° (Vertikal)"]
    )
    
    if not selected_angle_names:
        st.sidebar.warning("Mohon pilih minimal satu sudut arah!")
        return

    # ------------------------------------------
    # MODE 1: MATHEMATICS SANDBOX
    # ------------------------------------------
    if "1. GLCM" in app_mode:
        st.header("Mode 1: GLCM Mathematics Sandbox")
        st.markdown(
            "> **Tujuan Edukasi:** Memahami bagaimana setiap sel elemen koordinat $(i, j)$ "
            "pada matriks GLCM terbentuk dari pergeseran spasial matriks citra digital asli."
        )
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Pengaturan Matriks Toy")
            sandbox_type = st.selectbox(
                "Jenis Pola Citra Simulasi:",
                ["Garis Horizontal (4x4)", "Pola Catur (4x4)", "Acak / Random Noise (8x8)"]
            )
            gray_levels = st.selectbox("Jumlah Tingkat Keabuan (Ng):", [4, 8], index=0)
            
            # Generate Matriks
            toy_matrix = generate_sandbox_matrix(sandbox_type, gray_levels)
            
            st.write("**Matriks Citra Asli ($I$):**")
            st.dataframe(pd.DataFrame(toy_matrix))
            
            # Penjelasan Pergeseran Teoretis
            st.info("**Informasi Translasi Vektor Spasial:**")
            for angle_name in selected_angle_names:
                st.write(f"**{angle_name.split()[0]}**: `{ANGLE_SHIFTS[angle_name]}`")

        with col2:
            st.subheader("Hasil Kalkulasi GLCM")
            tabs = st.tabs(["Raw Matrix (Belum Dinormalisasi)", "Probability Matrix (Normalized)"])
            
            # Hitung dan Tampilkan per Sudut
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
                    
        # Ekstraksi Fitur untuk Sandbox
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
        st.markdown(
            "> **Tujuan Edukasi:** Memahami peran GLCM sebagai *Feature Extractor* untuk melatih "
            "model Machine learning dalam mengenali karakteristik objek berbasis pola tekstur regional."
        )
        
        # Pilihan input data
        data_source = st.radio("Pilih Sumber Data Citra:", ["Gunakan Dataset Prosedural Akademik", "Unggah Citra Mandiri (.jpg/.png)"])
        quantization_level = st.select_slider("Kuantisasi Level Warna Citra (Reduksi Dimensi):", options=[8, 16, 32, 64], value=16)
        
        if data_source == "Gunakan Dataset Prosedural Akademik":
            st.subheader("Melatih Model Klasifikasi dengan Dataset Prosedural")
            st.write("Sistem menghasilkan dataset tekstur sintetis secara otomatis: **Tekstur Bergaris**, **Tekstur Granular**, dan **Tekstur Blok**.")
            
            try:
                # 1. Ambil data internal ter-cached
                raw_imgs, raw_labels = generate_synthetic_texture_dataset()
                
                # Visualisasi sampel representatif tiap kelas
                sample_cols = st.columns(3)
                classes_unique = list(set(raw_labels))
                for idx, cls_name in enumerate(classes_unique):
                    cls_idx = raw_labels.index(cls_name)
                    with sample_cols[idx]:
                        st.image(raw_imgs[cls_idx], caption=f"Sampel Kelas: {cls_name}", width=150)
                
                # 2. Proses Fitur Ekstraksi Semua Data untuk ML
                st.write("*Mengekstrak fitur GLCM dari seluruh sampel dataset...*")
                angles_rad_list = [ANGLE_MAPPING[name] for name in selected_angle_names]
                
                all_extracted_features = []
                for img in raw_imgs:
                    # Kuantisasi citra
                    q_img = quantize_image(img, quantization_level)
                    # Ekstrak dataframe satu baris
                    df_single = get_all_features(q_img, [selected_distance], angles_rad_list, quantization_level)
                    
                    # Flatten baris fitur menjadi satu vektor baris tunggal
                    feature_vector = {}
                    for row_idx, row in df_single.iterrows():
                        ang = row['Sudut']
                        for prop in GLCM_PROPERTIES:
                            feature_vector[f"{prop.capitalize()}_{ang}"] = row[prop.capitalize()]
                    all_extracted_features.append(feature_vector)
                    
                df_dataset = pd.DataFrame(all_extracted_features)
                df_dataset['Label'] = raw_labels
                
                st.write("**Representasi Dataframe Fitur Siap Latih:**")
                st.dataframe(df_dataset.head(6), use_container_width=True)
                
                # 3. Model Training & Evaluasi
                st.write("---")
                st.subheader("Hasil Evaluasi Model (Random Forest Classifier)")
                
                X = df_dataset.drop(columns=['Label'])
                y = df_dataset['Label']
                
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
                
                clf = RandomForestClassifier(n_estimators=50, random_state=42)
                clf.fit(X_train, y_train)
                y_pred = clf.predict(X_test)
                
                # Render Metrik Evaluasi
                eval_col1, eval_col2 = st.columns(2)
                with eval_col1:
                    st.write("**Classification Report:**")
                    report_dict = classification_report(y_test, y_pred, output_dict=True)
                    st.dataframe(pd.DataFrame(report_dict).transpose().round(3))
                    
                with eval_col2:
                    st.write("**Confusion Matrix Heatmap:**")
                    cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)
                    fig_cm, ax_cm = plt.subplots(figsize=(4, 3))
                    sns.heatmap(cm, annot=True, fmt="d", xticklabels=clf.classes_, yticklabels=clf.classes_, cmap="Blues", ax=ax_cm, cbar=False)
                    plt.xticks(rotation=45)
                    plt.tight_layout()
                    st.pyplot(fig_cm)
                    plt.close(fig_cm)
                
                # Feature Importance Feature
                st.write("---")
                st.write("**Tingkat Kepentingan Fitur (Feature Importance):**")
                importances = clf.feature_importances_
                indices = np.argsort(importances)[::-1]
                
                df_importance = pd.DataFrame({
                    "Fitur GLCM": [X.columns[i] for i in indices],
                    "Skor Kepentingan": [importances[i] for i in indices]
                })
                
                fig_imp, ax_imp = plt.subplots(figsize=(8, 3))
                sns.barplot(data=df_importance.head(8), x="Skor Kepentingan", y="Fitur GLCM", ax=ax_imp, palette="viridis")
                ax_imp.set_title("Top 8 Fitur GLCM Paling Berpengaruh")
                st.pyplot(fig_imp)
                plt.close(fig_imp)
                
            except Exception as e:
                st.error(f"Terjadi kesalahan pemrosesan pipeline data internal: {str(e)}")
                
        else:
            # Skenario Unggah Citra Mandiri
            st.subheader("Analisis Gambar Mandiri")
            uploaded_file = st.file_uploader("Unggah berkas citra Anda:", type=["png", "jpg", "jpeg"])
            
            if uploaded_file is not None:
                try:
                    # Membaca file gambar dengan aman
                    img_raw = Image.open(uploaded_file).convert("L") # Auto-Grayscale conversion
                    img_np = np.array(img_raw)
                    
                    col_img1, col_img2 = st.columns(2)
                    with col_img1:
                        st.write("**Citra Grayscale Asli:**")
                        st.image(img_np, width=300)
                        
                    with col_img2:
                        st.write(f"**Hasil Kuantisasi (Level = {quantization_level}):**")
                        q_img_uploaded = quantize_image(img_np, quantization_level)
                        # Normalkan visualisasi untuk layar streamlit
                        st.image((q_img_uploaded * (255 // quantization_level)), width=300)
                        
                    # Hitung matriks GLCM gambar yang diunggah
                    st.write("---")
                    st.subheader("Analisis Distribusi Matriks Spasial")
                    
                    uploaded_tabs = st.tabs([name.split()[0] for name in selected_angle_names])
                    angles_rad_list = [ANGLE_MAPPING[name] for name in selected_angle_names]
                    
                    for i, name in enumerate(selected_angle_names):
                        with uploaded_tabs[i]:
                            rad = ANGLE_MAPPING[name]
                            norm_glcm_up = compute_single_glcm(q_img_uploaded, selected_distance, rad, quantization_level, normed=True)
                            fig_up = plot_heatmap(norm_glcm_up, f"Propabilitas GLCM Sudut {name.split()[0]}")
                            st.pyplot(fig_up)
                            plt.close(fig_up)
                            
                    # Ekstrak Fitur Gambar Unggahan
                    st.subheader("Nilai Vektor Fitur Tekstur Citra")
                    df_up_features = get_all_features(q_img_uploaded, [selected_distance], angles_rad_list, quantization_level)
                    st.dataframe(df_up_features, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Gagal memproses gambar. Pastikan file tidak korup dan berformat benar. Error detail: {str(e)}")
            else:
                st.info("Menunggu unggahan file citra dari pengguna untuk memulai analisis ekstraksi regional.")

if __name__ == "__main__":
    main()