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
    page_title="FAST Corner Real-Time Audit",
    page_icon="",
    layout="wide"
)

RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

# ==========================================
# FUNGSI UTAMA (LOGIC)
# ==========================================

def process_fast(image_array, threshold, nonmax_suppression, fast_type):
    """
    Implementasi FAST Corner Detection.
    Optimasi: Menggunakan objek detector yang konsisten untuk performa.
    """
    # Konversi ke Grayscale (Keperluan deteksi)
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    
    # Inisialisasi FAST detector
    # Type: 0 = 5_8, 1 = 7_12, 2 = 9_16 (Standard)
    fast = cv2.FastFeatureDetector_create(
        threshold=threshold, 
        nonmaxSuppression=nonmax_suppression,
        type=fast_type
    )
    
    # Deteksi Keypoints
    keypoints = fast.detect(gray, None)
    
    # Gambar Keypoints pada salinan citra RGB asli
    # Menggunakan cv2.drawKeypoints untuk standard industri
    image_out = cv2.drawKeypoints(
        image_array, 
        keypoints, 
        None, 
        color=(255, 0, 0), 
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )
    
    return image_out, len(keypoints)

class FastVideoProcessor:
    def __init__(self):
        self.threshold = 10
        self.nonmax_suppression = True
        self.fast_type = 2
        self.last_frame = None

    def recv(self, frame):
        # Ambil frame dalam format RGB24 (Mencegah masalah warna biru/tukar channel)
        img = frame.to_ndarray(format="rgb24")
        
        # Proses deteksi
        processed_img, _ = process_fast(
            img, self.threshold, self.nonmax_suppression, self.fast_type
        )
        
        # Simpan frame untuk fungsi capture
        self.last_frame = processed_img
        
        return frame.from_ndarray(processed_img, format="rgb24")

def save_artifact(image_array, output_dir):
    """Robust saving dengan penanganan BGR/RGB"""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(output_dir, f"fast_audit_{timestamp}.png")
    
    # Konversi RGB ke BGR sebelum cv2.imwrite agar warna file fisik akurat
    img_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    cv2.imwrite(filepath, img_bgr)
    return filepath

# ==========================================
# ANTARMUKA PENGGUNA (UI)
# ==========================================
def main():
    st.title("FAST Corner Real-Time Audit")
    st.markdown("Algoritma deteksi sudut berkecepatan tinggi, ideal untuk aplikasi *real-time* seperti Drone dan Robotik.")

    # --- SIDEBAR: Parameter FAST ---
    st.sidebar.header("Konfigurasi FAST")
    
    thresh = st.sidebar.slider("Threshold", 1, 100, 20, help="Ambang batas perbedaan intensitas piksel.")
    nms = st.sidebar.checkbox("Non-Max Suppression", value=True, help="Menghapus titik sudut yang berdekatan untuk hasil yang lebih bersih.")
    
    # Mapping tipe FAST sesuai OpenCV
    # TYPE_5_8 = 0, TYPE_7_12 = 1, TYPE_9_16 = 2
    f_type_label = st.sidebar.selectbox(
        "FAST Type", 
        ["TYPE_5_8", "TYPE_7_12", "TYPE_9_16"], 
        index=2
    )
    f_type = {"TYPE_5_8": 0, "TYPE_7_12": 1, "TYPE_9_16": 2}[f_type_label]
    
    st.sidebar.divider()
    out_dir = st.sidebar.text_input("Artifact Path", "/home/researcher/project/04-Artifacts/checkpoints")

    tab1, tab2 = st.tabs(["Live Webcam", "Static Image"])

    with tab1:
        # WebRTC Streamer dengan async_processing untuk mencegah lag
        ctx = webrtc_streamer(
            key="fast-realtime",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            video_processor_factory=FastVideoProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

        if ctx.video_processor:
            ctx.video_processor.threshold = thresh
            ctx.video_processor.nonmax_suppression = nms
            ctx.video_processor.fast_type = f_type

        st.divider()

        if st.button("Capture & Simpan Frame"):
            if ctx.video_processor and ctx.video_processor.last_frame is not None:
                captured_img = ctx.video_processor.last_frame
                st.subheader("Hasil Capture Terakhir")
                st.image(captured_img, use_container_width=True)

                try:
                    path = save_artifact(captured_img, out_dir)
                    st.success(f"Berhasil disimpan di server: `{path}`")
                except Exception as e:
                    st.error(f"Gagal simpan ke server: {e}")

                # Download ke PC
                buf = io.BytesIO()
                Image.fromarray(captured_img).save(buf, format="PNG")
                st.download_button(
                    label="Download ke PC",
                    data=buf.getvalue(),
                    file_name=f"fast_capture_{datetime.now().strftime('%H%M%S')}.png",
                    mime="image/png"
                )
            else:
                st.warning("Silakan tekan 'Start' pada webcam terlebih dahulu.")

    with tab2:
        uploaded_file = st.file_uploader("Unggah Gambar", type=['png', 'jpg', 'jpeg', 'webp'])
        if uploaded_file:
            img = Image.open(uploaded_file).convert('RGB')
            img_arr = np.array(img)
            with st.spinner("Memproses..."):
                res, count = process_fast(img_arr, thresh, nms, f_type)
            
            st.success(f"Terdeteksi {count} titik sudut (Keypoints).")
            st.image([img_arr, res], caption=["Original", "FAST Result"], use_container_width=True)
            
            if st.button("Simpan Hasil Statis ke Server"):
                st.info(f"Tersimpan di: {save_artifact(res, out_dir)}")

if __name__ == "__main__":
    main()