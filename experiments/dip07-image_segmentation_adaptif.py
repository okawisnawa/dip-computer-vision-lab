import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image

# ==========================================
# 1. KONFIGURASI HALAMAN & UTILITY
# ==========================================
st.set_page_config(
    page_title="Media Ajar Segmentasi Citra",
    layout="wide",
    initial_sidebar_state="expanded"
)

def buat_citra_contoh():
    """Membuat citra tiruan dengan gradien cahaya untuk demonstrasi yang ideal"""
    # Buat background gradien (simulasi pencahayaan buruk)
    x = np.linspace(50, 200, 500)
    y = np.linspace(50, 200, 500)
    xv, yv = np.meshgrid(x, y)
    bg = np.uint8(xv)
    img = cv2.merge([bg, bg, bg])
    
    # Tambahkan beberapa objek geometris dengan kontras berbeda
    cv2.circle(img, (150, 150), 50, (220, 220, 220), -1)      # Kiri Atas
    cv2.rectangle(img, (300, 100), (420, 220), (20, 20, 20), -1) # Kanan Atas
    cv2.circle(img, (250, 380), 60, (140, 140, 140), -1)      # Tengah Bawah
    
    # Tambahkan sedikit noise/derau halus
    noise = np.random.normal(0, 5, img.shape).astype(np.int16)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img

# ==========================================
# 2. HEADER & SIDEBAR INPUT
# ==========================================
st.title("Segmentasi Citra Digital")
st.markdown("""
Terdapat 3 pilar utama dalam segmentasi citra: 
**Thresholding**, **Connected Component Labeling (CCL)**, dan **Clustering**.
""")

st.sidebar.header("Sumber Citra")
sumber_citra = st.sidebar.radio("Pilih Gambar:", ("Gunakan Gambar Contoh \
                                (Rekomendasi)", "Unggah Gambar Sendiri"))

if sumber_citra == "Unggah Gambar Sendiri":
    file_terunggah = st.sidebar.file_uploader("Unggah File (PNG, JPG, JPEG)\
                                              ", type=["png", "jpg", "jpeg"])
    if file_terunggah is not None:
        citra_asli = np.array(Image.open(file_terunggah).convert("RGB"))
    else:
        st.sidebar.warning("Menunggu gambar diunggah.\
                            Mengalihkan ke gambar contoh...")
        citra_asli = buat_citra_contoh()
else:
    citra_asli = buat_citra_contoh()

# Siapkan versi Grayscale untuk operasi Thresholding & CCL
if len(citra_asli.shape) == 3:
    citra_gray = cv2.cvtColor(citra_asli, cv2.COLOR_RGB2GRAY)
else:
    citra_gray = citra_asli.copy()

# Tampilkan Citra Input di Sidebar bawah sebagai referensi tetap
st.sidebar.image(citra_asli, caption="Citra Input Referensi", use_container_width=True)

# ==========================================
# 3. INTERFACE TABS (BAHAN KAJIAN)
# ==========================================
tab1, tab2, tab3 = st.tabs([
    "1. Konsep Thresholding", 
    "2. Penandaan Komponen Terhubung (CCL)", 
    "3. Segmentasi Berbasis Clustering"
])

# ------------------------------------------
# TAB 1: THRESHOLDING (GLOBAL VS ADAPTIVE)
# ------------------------------------------
with tab1:
    st.header("Kajian 1: Global vs Local Adaptive Thresholding")
    st.write("""
    * **Global Thresholding (Otsu):** Mencari satu nilai ambang tunggal \
             untuk *seluruh* citra. Sangat rentan gagal jika ada gradien \
             cahaya/bayangan.
    * **Local Adaptive Thresholding:** Menghitung ambang batas yang berbeda \
             untuk *setiap wilayah kecil* (tetangga piksel). \
             Sangat kuat terhadap perubahan iluminasi.
    """)
    
    st.subheader("Parameter Pengendali")
    col_param1, col_param2 = st.columns(2)
    
    with col_param1:
        st.caption("Pilihan untuk Adaptive Thresholding:")
        ukuran_blok = st.slider("Ukuran Blok Tetangga (Wajib Ganjil):\
                                ", 3, 99, 25, step=2)
        konstanta_c = st.slider("Konstanta C (Pengurang Mean):", -10, 20, 5)
        
    with col_param2:
        metode_adaptif = st.selectbox("Metode Adaptif:\
                                      ", ["Gaussian (Rekomendasi)", "Mean"])
        tipe_adaptif = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if metode_adaptif == "Gaussian \
             (Rekomendasi)" else cv2.ADAPTIVE_THRESH_MEAN_C

    # Eksekusi Algoritma
    # a. Global Otsu
    mode_otsu = cv2.THRESH_BINARY + cv2.THRESH_OTSU
    nilai_threshold, biner_global = cv2.threshold(citra_gray, 0, 255, mode_otsu)
    
    # b. Local Adaptive
    biner_adaptif = cv2.adaptiveThreshold(
        citra_gray, 255, tipe_adaptif, cv2.THRESH_BINARY, ukuran_blok, konstanta_c
    )
    
    # Visualisasi Hasil Tab 1
    col_out1, col_out2 = st.columns(2)
    with col_out1:
        st.subheader(f"Global Thresholding (Otsu's T={int(nilai_threshold)})")
        st.image(biner_global, use_container_width=True, channels="GRAY")
        st.info("**Analisis Pengajaran:** Perhatikan bagaimana bagian\
                 yang gelap/terang akibat gradien gagal disegmentasi dengan benar.")
        
    with col_out2:
        st.subheader("Local Adaptive Thresholding")
        st.image(biner_adaptif, use_container_width=True, channels="GRAY")
        st.info("**Analisis Pengajaran:** Batas objek tetap terjaga\
                 dengan konsisten meskipun intensitas latar belakangnya berubah\
                 secara gradual.")

# ------------------------------------------
# TAB 2: CONNECTED COMPONENT LABELING (CCL)
# ------------------------------------------
with tab2:
    st.header("Kajian 2: Penandaan Komponen Terhubung (CCL)")
    st.write("""
    Setelah citra diubah menjadi biner (hitam-putih), komputer perlu \
             mengelompokkan piksel-piksel putih yang saling bersentuhan 
    menjadi satu objek independen dan memberikannya **Label ID unik**.
    """)
    
    # Pilih basis citra biner dari Tab 1 untuk diproses ke CCL
    pilihan_biner = st.selectbox("Pilih Citra Biner Sumber\
                     untuk CCL:", ("Hasil Global Otsu", "Hasil Local Adaptive"))
    citra_biner_input = biner_global if pilihan_biner == \
        "Hasil Global Otsu" else biner_adaptif
    
    # Pastikan background 0 (hitam) objek 255 (putih), 
    # ijinkan user melakukan inversi jika perlu
    if st.checkbox("Inversi Citra Biner (Tukar Hitam/Putih)", value=False):
        citra_biner_input = cv2.bitwise_not(citra_biner_input)

    # Eksekusi CCL
    jumlah_label, peta_label, statistik, pusat_massa =\
          cv2.connectedComponentsWithStats(citra_biner_input)
    
    # Warnai Label agar menarik secara visual (Color-coding)
    # Gunakan peta warna HSV agar visualisasi antar objek kontras
    peta_label_warna = np.zeros((peta_label.shape[0], peta_label.shape[1], 3), \
                                dtype=np.uint8)
    if jumlah_label > 1:
        hue = np.uint8(179 * peta_label / jumlah_label)
        sat = np.ones_like(hue) * 255
        val = np.ones_like(hue) * 255
        val[peta_label == 0] = 0 # Latar belakang tetap hitam
        hsv = cv2.merge([hue, sat, val])
        peta_label_warna = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    # Tampilkan Output Komponen
    col_ccl1, col_ccl2 = st.columns([3, 2])
    
    with col_ccl1:
        st.subheader("Visualisasi Hasil Penabelan Komponen")
        st.image(peta_label_warna, use_container_width=True, caption=f"Terdeteksi\
                  {jumlah_label - 1} Objek (Latar belakang diabaikan)")
        
    with col_ccl2:
        st.subheader("Data Metrik Karakteristik Objek")
        st.metric(label="Total Komponen Unik", value=f"{jumlah_label - 1} Objek")
        
        # Buat tabel properti statistik objek untuk dianalisis mahasiswa
        list_data = []
        for i in range(1, jumlah_label): # Mulai dari 1, indeks 0 adalah background
            list_data.append({
                "ID Objek": i,
                "Luas (Piksel)": statistik[i, cv2.CC_STAT_AREA],
                "Koordinat X": int(pusat_massa[i][0]),
                "Koordinat Y": int(pusat_massa[i][1])
            })
        
        if list_data:
            df_stats = pd.DataFrame(list_data)
            st.dataframe(df_stats, use_container_width=True, hide_index=True)
        else:
            st.write("Tidak ada objek terdeteksi. Coba sesuaikan thresholding\
                      atau inversi citranya.")

# ------------------------------------------
# TAB 3: CLUSTERING (K-MEANS)
# ------------------------------------------
with tab3:
    st.header("Kajian 3: Segmentasi Berbasis Clustering (K-Means)")
    st.write("""
    Berbeda dengan thresholding yang kaku atau CCL yang bergantung pada \
             konektivitas spasial, **Clustering (K-Means)** mengelompokkan piksel\
              berdasarkan kedekatannya di ruang warna (RGB), tanpa memedulikan \
             di mana letak koordinat piksel tersebut berada.
    """)
    
    # Pengendali Jumlah Cluster
    jumlah_k = st.slider("Jumlah Klaster Warna (Nilai K):", 2, 8, 3)
    
    # Pemrosesan Data untuk K-Means OpenCV
    # Mengubah citra 2D (M x N x 3) menjadi array 1D panjang 
    # berisi data warna (Piksel x 3 Channel)
    vektor_piksel = citra_asli.reshape((-1, 3)).astype(np.float32)
    
    # Kriteria Berhentinya Algoritma (Iterasi maks 100 atau akurasi epsilon 0.2)
    kriteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    
    # Jalankan K-Means
    _, label_klaster, pusat_warna = cv2.kmeans(
        vektor_piksel, jumlah_k, None, kriteria, 10, cv2.KMEANS_RANDOM_CENTERS
    )
    
    # Konversi kembali pusat warna menjadi uint8
    pusat_warna = np.uint8(pusat_warna)
    
    # Rekonstruksi kembali data array menjadi bentuk citra semula
    citra_terklaster_vektor = pusat_warna[label_klaster.flatten()]
    citra_segmentasi_kmeans = citra_terklaster_vektor.reshape((citra_asli.shape))
    
    # Tampilkan Hasil Gambar Klaster
    col_cluster1, col_cluster2 = st.columns(2)
    
    with col_cluster1:
        st.subheader("Citra Asli Semula")
        st.image(citra_asli, use_container_width=True)
        
    with col_cluster2:
        st.subheader(f"Hasil Segmentasi K-Means (K={jumlah_k})")
        st.image(cv2.convertScaleAbs(citra_segmentasi_kmeans), \
                 use_container_width=True)
        st.success("**Analisis:** Perhatikan bagaimana piksel dengan \
                   karakteristik warna yang mirip langsung dipaksa melebur \
                   menjadi satu warna representatif (pusat klaster), memisahkan \
                   layer dengan halus.")

# ==========================================
# 4. FOOTER & INFORMASI TEKNIS
# ==========================================
st.divider()
st.markdown("""
<small style='color: grey;'>
*Dibuat untuk tujuan edukasi Pengolahan Citra Digital. Library Utama: \
            OpenCV Python, Streamlit UI, Numpy, & Pandas.*
</small>
""", unsafe_allow_html=True)