import streamlit as st
import cv2
import numpy as np
from PIL import Image

# 1. Konfigurasi Halaman Utama
st.set_page_config(page_title="Jobsheet Interaktif: Morfologi Citra", layout="wide")

st.title("Digital Image Processing")
st.subheader("Modul: Morfologi Citra dan Analisis Bentuk")
st.markdown("""
Aplikasi ini mendemonstrasikan operasi morfologi matematis. 
Silakan atur **Structuring Element (SE)** pada panel di sebelah kiri dan amati bagaimana 
teori himpunan berinteraksi dengan piksel citra.
""")

# 2. Fungsi Bantuan (Dummy Image)
@st.cache_data #mempercepat saat load data
def create_dummy_image():
    """Membuat citra biner sederhana jika user belum mengunggah gambar"""
    img = np.zeros((300, 300), dtype=np.uint8)
    # Membuat objek kotak dan lingkaran
    cv2.rectangle(img, (50, 50), (150, 150), 255, -1)
    cv2.circle(img, (200, 200), 40, 255, -1)
    # Menambahkan noise (Salt and Pepper)
    noise = np.random.randint(0, 2, (300, 300), dtype=np.uint8) * 255
    img[noise > 240] = 255  # Salt
    img[noise < 10] = 0     # Pepper
    return img

# 3. Panel Samping (Sidebar) untuk Kontrol
st.sidebar.header("1. Pengaturan Input")
uploaded_file = st.sidebar.file_uploader("Unggah Citra Anda (Opsional)", type=['png', 'jpg', 'jpeg'])

st.sidebar.header("2. Structuring Element (SE)")
se_shape = st.sidebar.selectbox("Bentuk SE", ["Rectangle (Kotak)", "Cross (Silang)", "Ellipse (Elips)"])
se_size = st.sidebar.slider("Ukuran SE (Matriks N x N)", min_value=3, max_value=21, value=5, step=2)

st.sidebar.header("3. Operasi Morfologi")
operation = st.sidebar.selectbox(
    "Pilih Operasi", 
    ["Erosion", "Dilation", "Opening", "Closing", "Morphological Gradient", "Top Hat", "Black Hat"]
)

# Pemetaan bentuk SE ke konstanta OpenCV
shape_dict = {
    "Rectangle (Kotak)": cv2.MORPH_RECT,
    "Cross (Silang)": cv2.MORPH_CROSS,
    "Ellipse (Elips)": cv2.MORPH_ELLIPSE
}
kernel = cv2.getStructuringElement(shape_dict[se_shape], (se_size, se_size))

# 4. Memproses Citra Input
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('L') # Convert to Grayscale
    img_array = np.array(image)
    
    st.sidebar.header("Pre-processing")
    threshold_val = st.sidebar.slider("Nilai Threshold (Binarisasi)", 0, 255, 127)
    _, img_binary = cv2.threshold(img_array, threshold_val, 255, cv2.THRESH_BINARY)
else:
    img_binary = create_dummy_image()

# 5. Eksekusi Operasi Morfologi
if operation == "Erosion":
    result_img = cv2.erode(img_binary, kernel, iterations=1)
    math_formula = r"A \ominus B = \{z \mid (B)_z \subseteq A\}"
    desc = "Menggerus batas objek *foreground*. Piksel diset ke 1 hanya jika \
        **seluruh** elemen SE berada di dalam objek."
elif operation == "Dilation":
    result_img = cv2.dilate(img_binary, kernel, iterations=1)
    math_formula = r"A \oplus B = \{z \mid (\hat{B})_z \cap A \neq \emptyset\}"
    desc = "Menebalkan batas objek *foreground*. Piksel diset ke 1 jika **setidaknya \
         satu** elemen SE menyentuh objek."
elif operation == "Opening":
    result_img = cv2.morphologyEx(img_binary, cv2.MORPH_OPEN, kernel)
    math_formula = r"A \circ B = (A \ominus B) \oplus B"
    desc = "Erosi diikuti oleh Dilasi. Sangat efektif untuk **menghapus noise \
        titik (salt)** di luar objek."
elif operation == "Closing":
    result_img = cv2.morphologyEx(img_binary, cv2.MORPH_CLOSE, kernel)
    math_formula = r"A \bullet B = (A \oplus B) \ominus B"
    desc = "Dilasi diikuti oleh Erosi. Sangat efektif untuk **menutup lubang \
        (pepper)** di dalam objek."
elif operation == "Morphological Gradient":
    result_img = cv2.morphologyEx(img_binary, cv2.MORPH_GRADIENT, kernel)
    math_formula = r"Gradient(A) = (A \oplus B) - (A \ominus B)"
    desc = "Selisih antara Dilasi dan Erosi. Digunakan untuk \
        **ekstraksi tepi/batas** objek yang tebal."
elif operation == "Top Hat":
    result_img = cv2.morphologyEx(img_binary, cv2.MORPH_TOPHAT, kernel)
    math_formula = r"TopHat(A) = A - (A \circ B)"
    desc = "Selisih antara citra asli dan hasil Opening. Digunakan untuk \
        menonjolkan elemen yang lebih kecil dari SE."
else: # Black Hat
    result_img = cv2.morphologyEx(img_binary, cv2.MORPH_BLACKHAT, kernel)
    math_formula = r"BlackHat(A) = (A \bullet B) - A"
    desc = "Selisih antara hasil Closing dan citra asli. Menonjolkan objek \
        gelap (lubang) berlatar terang."

# 6. Visualisasi UI Utama
col1, col2, col3 = st.columns([1, 1, 1.2])

with col1:
    st.subheader("Citra Awal (Biner)")
    st.image(img_binary, use_column_width=True, clamp=True, channels='GRAY')

with col2:
    st.subheader(f"Hasil: {operation}")
    st.image(result_img, use_column_width=True, clamp=True, channels='GRAY')

with col3:
    st.subheader("Analisis Matematis")
    st.info(desc)
    st.latex(math_formula)
    
    st.markdown(f"**Bentuk Kernel (SE): {se_shape} | Ukuran: {se_size}x{se_size}**")
    # Menampilkan matriks kernel untuk melihat 'probe'-nya
    st.write("Matriks Structuring Element (B):")
    st.dataframe(kernel, use_container_width=True)

st.divider()
st.caption("Digital Image Processing Laboratory.")