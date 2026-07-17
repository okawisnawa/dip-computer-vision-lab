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
    page_title="Shi-Tomasi Corner Real-Time Audit",
    page_icon="",
    layout="wide"
)

RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

# ==========================================
# FUNGSI UTAMA (LOGIC)
# ==========================================

def process_shi_tomasi(image_array, max_corners, quality_level, min_distance):
    """
    Implementasi Shi-Tomasi Corner Detection (Good Features to Track).
    Output: RGB Image dengan penanda titik.
    """
    # Konversi ke Grayscale untuk pemrosesan OpenCV
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    
    # Shi-Tomasi Algorithm
    corners = cv2.goodFeaturesToTrack(
        gray, 
        maxCorners=max_corners, 
        qualityLevel=quality_level, 
        minDistance=min_distance
    )
    
    image_out = np.copy(image_array)
    
    if corners is not None:
        # Menggunakan np.intp sebagai pengganti np.int0 (Modern NumPy Standard)
        corners = np.intp(corners)
        
        for i in corners:
            x, y = i.ravel()
            # Gambar lingkaran kecil pada titik sudut yang terdeteksi
            cv2.circle(image_out, (x, y), 5, (255, 0, 0), -1) # Merah (RGB)
            
    return image_out, 0 if corners is None else len(corners)

class ShiTomasiVideoProcessor:
    def __init__(self):
        self.max_corners = 100
        self.quality_level = 0.01
        self.min_distance = 10
        self.last_frame = None

    def recv(self, frame):
        # Ambil frame dalam format RGB (Video Capture tidak akan biru)
        img = frame.to_ndarray(format="rgb24")
        
        # Proses deteksi
        processed_img, _ = process_shi_tomasi(
            img, self.max_corners, self.quality_level, self.min_distance
        )
        
        self.last_frame = processed_img
        
        return frame.from_ndarray(processed_img, format="rgb24")

def save_artifact(image_array, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(output_dir, f"shi_tomasi_audit_{timestamp}.png")
    
    # Konversi RGB ke BGR khusus untuk penyimpanan file fisik
    img_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    cv2.imwrite(filepath, img_bgr)
    return filepath

# ==========================================
# ANTARMUKA PENGGUNA (UI)
# ==========================================
def main():
    st.title("Shi-Tomasi Corner Real-Time Audit")
    st.markdown("Algoritma *Good Features to Track* untuk deteksi fitur citra yang lebih stabil.")

    # --- SIDEBAR: Parameter Shi-Tomasi ---
    st.sidebar.header("Konfigurasi Shi-Tomasi")
    
    max_c = st.sidebar.slider("Max Corners", 1, 500, 100, help="Jumlah maksimum sudut yang dideteksi.")
    q_level = st.sidebar.slider("Quality Level", 0.01, 1.0, 0.01, 0.01, help="Parameter kualitas (0-1). Sudut di bawah ini ditolak.")
    min_d = st.sidebar.slider("Min Distance", 1, 100, 10, help="Jarak Euclidean minimum antar sudut.")
    
    st.sidebar.divider()
    out_dir = st.sidebar.text_input("Artifact Path", "/home/researcher/project/04-Artifacts/checkpoints")

    tab1, tab2 = st.tabs(["Live Webcam", "Static Image"])

    with tab1:
        # Pemrosesan asinkronus agar tidak macet/lag
        ctx = webrtc_streamer(
            key="shi-tomasi-realtime",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            video_processor_factory=ShiTomasiVideoProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True, # Anti-lag
        )

        if ctx.video_processor:
            ctx.video_processor.max_corners = max_c
            ctx.video_processor.quality_level = q_level
            ctx.video_processor.min_distance = min_d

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

                buf = io.BytesIO()
                Image.fromarray(captured_img).save(buf, format="PNG")
                st.download_button(
                    label="Download ke PC",
                    data=buf.getvalue(),
                    file_name=f"shitomasi_{datetime.now().strftime('%H%M%S')}.png",
                    mime="image/png"
                )
            else:
                st.warning("Pastikan kamera sudah aktif (Klik 'Start').")

    with tab2:
        uploaded_file = st.file_uploader("Unggah Gambar", type=['png', 'jpg', 'jpeg', 'webp'])
        if uploaded_file:
            img = Image.open(uploaded_file).convert('RGB')
            img_arr = np.array(img)
            with st.spinner("Memproses..."):
                res, count = process_shi_tomasi(img_arr, max_c, q_level, min_d)
            
            st.success(f"Terdeteksi {count} sudut.")
            st.image([img_arr, res], caption=["Original", "Shi-Tomasi Result"], use_container_width=True)
            
            if st.button("Simpan Hasil Statis ke Server"):
                st.info(f"Tersimpan di: {save_artifact(res, out_dir)}")

if __name__ == "__main__":
    main()