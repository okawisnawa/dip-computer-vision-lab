import streamlit as st
import cv2
import numpy as np
import os
from datetime import datetime
from PIL import Image
import io
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="AGAST Corner Real-Time Audit",
    page_icon="",
    layout="wide"
)

RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

# Pemetaan Konstanta AGAST untuk mencegah AttributeError
# Menggunakan namespace cv2.AgastFeatureDetector sesuai standar OpenCV terbaru
AGAST_TYPES = {
    "AGAST_5_8": cv2.AgastFeatureDetector_AGAST_5_8,
    "AGAST_7_12d": cv2.AgastFeatureDetector_AGAST_7_12d,
    "AGAST_7_12s": cv2.AgastFeatureDetector_AGAST_7_12s,
    "OAST_9_16": cv2.AgastFeatureDetector_OAST_9_16,
}

# ==========================================
# FUNGSI UTAMA (LOGIC)
# ==========================================

def process_agast(image_array, threshold, nonmax_suppression, agast_type_idx):
    """
    Implementasi AGAST Corner Detection yang robust.
    """
    # 1. Konversi ke Grayscale
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    
    # 2. Inisialisasi AGAST detector
    # agast_type_idx adalah nilai integer dari konstanta OpenCV
    agast = cv2.AgastFeatureDetector_create(
        threshold=threshold, 
        nonmaxSuppression=nonmax_suppression,
        type=agast_type_idx
    )
    
    # 3. Deteksi Keypoints
    keypoints = agast.detect(gray, None)
    
    # 4. Visualisasi (Output RGB untuk Streamlit)
    # Menggunakan cv2.drawKeypoints untuk menghindari manipulasi array manual (anti np.int0 error)
    image_out = cv2.drawKeypoints(
        image_array, 
        keypoints, 
        None, 
        color=(0, 255, 0), # Hijau untuk membedakan dengan Harris/FAST sebelumnya
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )
    
    return image_out, len(keypoints)

class AgastVideoProcessor:
    def __init__(self):
        self.threshold = 10
        self.nonmax_suppression = True
        self.agast_type_idx = cv2.AgastFeatureDetector_OAST_9_16
        self.last_frame = None

    def recv(self, frame):
        img = frame.to_ndarray(format="rgb24")
        
        # Proses deteksi
        processed_img, _ = process_agast(
            img, self.threshold, self.nonmax_suppression, self.agast_type_idx
        )
        
        self.last_frame = processed_img
        return frame.from_ndarray(processed_img, format="rgb24")

def save_artifact(image_array, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(output_dir, f"agast_audit_{timestamp}.png")
    
    # Konversi RGB ke BGR sebelum cv2.imwrite
    img_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    cv2.imwrite(filepath, img_bgr)
    return filepath

# ==========================================
# ANTARMUKA PENGGUNA (UI)
# ==========================================
def main():
    st.title("AGAST Corner Real-Time Audit")
    st.info("Adaptive and Generic Accelerated Segment Test (AGAST) - Deteksi sudut yang lebih adaptif untuk lingkungan dinamis.")

    # --- SIDEBAR ---
    st.sidebar.header("Parameter AGAST")
    
    thresh = st.sidebar.slider("Threshold", 1, 100, 20)
    nms = st.sidebar.checkbox("Non-Max Suppression", value=True)
    
    # Pilihan tipe dengan Mapping yang aman
    type_label = st.sidebar.selectbox(
        "AGAST Type", 
        list(AGAST_TYPES.keys()), 
        index=3 # Default ke OAST_9_16
    )
    selected_type = AGAST_TYPES[type_label]
    
    st.sidebar.divider()
    out_dir = st.sidebar.text_input("Artifact Path", "/home/researcher/project/04-Artifacts/checkpoints")

    tab1, tab2 = st.tabs(["Live Webcam", "Static Image"])

    with tab1:
        ctx = webrtc_streamer(
            key="agast-realtime",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            video_processor_factory=AgastVideoProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True, # Penting untuk mencegah lag
        )

        if ctx.video_processor:
            ctx.video_processor.threshold = thresh
            ctx.video_processor.nonmax_suppression = nms
            ctx.video_processor.agast_type_idx = selected_type

        st.divider()

        if st.button("📸 Capture & Simpan Frame"):
            if ctx.video_processor and ctx.video_processor.last_frame is not None:
                captured_img = ctx.video_processor.last_frame
                st.subheader("Hasil Analisis Terakhir")
                st.image(captured_img, use_container_width=True)

                try:
                    path = save_artifact(captured_img, out_dir)
                    st.success(f"Berhasil disimpan di server: `{path}`")
                except Exception as e:
                    st.error(f"Gagal simpan ke server: {e}")
            else:
                st.warning("Kamera belum aktif.")

    with tab2:
        uploaded_file = st.file_uploader("Unggah Gambar", type=['png', 'jpg', 'jpeg', 'webp'])
        if uploaded_file:
            img = Image.open(uploaded_file).convert('RGB')
            img_arr = np.array(img)
            with st.spinner("Memproses..."):
                res, count = process_agast(img_arr, thresh, nms, selected_type)
            
            st.success(f"Terdeteksi {count} titik sudut.")
            st.image([img_arr, res], caption=["Original", "AGAST Result"], use_container_width=True)

if __name__ == "__main__":
    main()