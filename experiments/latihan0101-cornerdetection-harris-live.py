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
    page_title="Harris Corner Real-Time Audit",
    page_icon="",
    layout="wide"
)

RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

# ==========================================
# FUNGSI UTAMA (LOGIC)
# ==========================================

def process_harris(image_array, block_size, ksize, k, threshold_ratio):
    """Memastikan pemrosesan dalam ruang warna RGB"""
    # Pastikan input adalah RGB
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    gray = np.float32(gray)
    
    # Harris Corner
    dst = cv2.cornerHarris(gray, block_size, ksize, k)
    dst = cv2.dilate(dst, None)
    
    # Output tetap dalam RGB untuk Streamlit
    image_out = np.copy(image_array)
    threshold = threshold_ratio * dst.max()
    
    # Menandai sudut dengan Merah Murni [255, 0, 0] di RGB
    image_out[dst > threshold] = [255, 0, 0]
    
    return image_out

class HarrisVideoProcessor:
    def __init__(self):
        self.block_size = 2
        self.ksize = 3
        self.k = 0.04
        self.threshold_ratio = 0.01
        self.last_frame = None # Menyimpan frame secara internal di processor

    def recv(self, frame):
        # Ambil frame dalam format RGB (Mencegah masalah warna biru)
        img = frame.to_ndarray(format="rgb24")
        
        # Proses deteksi
        processed_img = process_harris(
            img, self.block_size, self.ksize, self.k, self.threshold_ratio
        )
        
        # Simpan ke internal variabel untuk ditarik oleh UI
        self.last_frame = processed_img
        
        return frame.from_ndarray(processed_img, format="rgb24")

def save_artifact(image_array, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(output_dir, f"harris_audit_{timestamp}.png")
    
    # PENTING: Konversi kembali ke BGR sebelum cv2.imwrite agar warna tidak tertukar saat dibuka di OS
    img_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    cv2.imwrite(filepath, img_bgr)
    return filepath

# ==========================================
# ANTARMUKA PENGGUNA (UI)
# ==========================================
def main():
    st.title("Harris Corner Real-Time Audit")

    # --- SIDEBAR ---
    st.sidebar.header("Parameter Deteksi")
    b_size = st.sidebar.slider("Block Size", 2, 10, 2)
    k_size = st.sidebar.slider("Aperture (ksize)", 1, 7, 3, step=2)
    k_val = st.sidebar.slider("Harris k", 0.01, 0.10, 0.04)
    t_ratio = st.sidebar.slider("Threshold Ratio", 0.001, 0.1, 0.01, format="%.3f")
    
    st.sidebar.divider()
    out_dir = st.sidebar.text_input("Artifact Path", "/home/researcher/project/04-Artifacts/checkpoints")

    tab1, tab2 = st.tabs(["Live Webcam", "Static Image"])

    with tab1:
        # Menggunakan VideoProcessor (Standard Baru)
        ctx = webrtc_streamer(
            key="harris-realtime",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            video_processor_factory=HarrisVideoProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )

        # Update parameter ke processor yang sedang berjalan
        if ctx.video_processor:
            ctx.video_processor.block_size = b_size
            ctx.video_processor.ksize = k_size
            ctx.video_processor.k = k_val
            ctx.video_processor.threshold_ratio = t_ratio

        st.divider()

        # Tombol Capture yang lebih robust
        if st.button("📸 Capture & Simpan Frame"):
            if ctx.video_processor and ctx.video_processor.last_frame is not None:
                # Ambil frame terakhir langsung dari processor
                captured_img = ctx.video_processor.last_frame
                
                st.subheader("Hasil Analisis Terakhir")
                st.image(captured_img, use_container_width=True)

                # Simpan otomatis ke server (Artifacts)
                try:
                    path = save_artifact(captured_img, out_dir)
                    st.success(f"Berhasil disimpan di server: `{path}`")
                except Exception as e:
                    st.error(f"Gagal simpan ke server: {e}")

                # Tombol Download untuk lokal
                buf = io.BytesIO()
                Image.fromarray(captured_img).save(buf, format="PNG")
                st.download_button(
                    label="Download ke PC",
                    data=buf.getvalue(),
                    file_name=f"harris_capture_{datetime.now().strftime('%H%M%S')}.png",
                    mime="image/png"
                )
            else:
                st.warning("Kamera belum aktif atau belum ada frame yang diproses. Klik 'Start' di atas.")

    with tab2:
        uploaded_file = st.file_uploader("Unggah Gambar", type=['png', 'jpg', 'jpeg', 'webp'])
        if uploaded_file:
            img = Image.open(uploaded_file).convert('RGB')
            img_arr = np.array(img)
            with st.spinner("Memproses..."):
                res = process_harris(img_arr, b_size, k_size, k_val, t_ratio)
            
            st.image([img_arr, res], caption=["Original", "Harris Result"], use_container_width=True)
            
            # Export Static
            if st.button("Simpan Hasil Statis ke Server"):
                st.info(f"Tersimpan di: {save_artifact(res, out_dir)}")

if __name__ == "__main__":
    main()