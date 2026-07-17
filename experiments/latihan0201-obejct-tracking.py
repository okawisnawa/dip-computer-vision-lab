import streamlit as st
import cv2
import numpy as np
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import threading

# ==========================================
# KONFIGURASI HALAMAN & RTC
# ==========================================
st.set_page_config(page_title="Lucas-Kanade Pro-Tracker", page_icon="", layout="wide")

# Konfigurasi STUN server untuk mencegah koneksi lambat/hang
RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}]}
)

# ==========================================
# TRACKING ENGINE (LUCAS-KANADE)
# ==========================================

class LucasKanadeProcessor:
    def __init__(self):
        # Parameter Shi-Tomasi Corner Detection (untuk inisialisasi titik)
        self.feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)
        
        # Parameter Lucas-Kanade Optical Flow
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        # State Management
        self.old_gray = None
        self.p0 = None
        self.mask = None
        self.color = np.random.randint(0, 255, (100, 3)).tolist()
        self.lock = threading.Lock()
        self.reset_tracking = False

    def request_reset(self):
        with self.lock:
            self.reset_tracking = True

    def recv(self, frame):
        img = frame.to_ndarray(format="rgb24")
        
        with self.lock:
            # 1. Konversi ke Grayscale untuk Optical Flow
            frame_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

            # 2. Inisialisasi atau Reset Tracking
            if self.old_gray is None or self.reset_tracking or self.p0 is None:
                self.old_gray = frame_gray.copy()
                self.p0 = cv2.goodFeaturesToTrack(frame_gray, mask=None, **self.feature_params)
                self.mask = np.zeros_like(img)
                self.reset_tracking = False
                return frame.from_ndarray(img, format="rgb24")

            # 3. Hitung Lucas-Kanade Optical Flow
            p1, st_pts, err = cv2.calcOpticalFlowPyrLK(
                self.old_gray, frame_gray, self.p0, None, **self.lk_params
            )

            # 4. Seleksi titik yang valid (status == 1)
            if p1 is not None:
                good_new = p1[st_pts == 1]
                good_old = self.p0[st_pts == 1]

                # 5. Visualisasi Trajektori (Drawing)
                for i, (new, old) in enumerate(zip(good_new, good_old)):
                    a, b = new.ravel().astype(int)
                    c, d = old.ravel().astype(int)
                    self.mask = cv2.line(self.mask, (a, b), (c, d), self.color[i % 100], 2)
                    img = cv2.circle(img, (a, b), 5, self.color[i % 100], -1)

                output_img = cv2.add(img, self.mask)

                # 6. Update State untuk frame berikutnya
                self.old_gray = frame_gray.copy()
                self.p0 = good_new.reshape(-1, 1, 2)
                
                # Jika titik hilang (tracking gagal), reset otomatis pada frame selanjutnya
                if len(good_new) < 5:
                    self.reset_tracking = True
            else:
                output_img = img
                self.reset_tracking = True

        return frame.from_ndarray(output_img, format="rgb24")

# ==========================================
# INTERFACE (UI)
# ==========================================

def main():
    st.title("Professional Lucas-Kanade Tracker")
    st.markdown("""
    Sistem tracking berbasis **Sparse Optical Flow**. 
    Algoritma ini melacak pergerakan titik-titik fitur (corners) antar frame secara diferensial.
    """)

    # Sidebar Controls
    st.sidebar.header("Tracking Control")
    if st.sidebar.button("Redetect Features", help="Cari ulang titik sudut baru untuk dilacak"):
        st.session_state["reset_flag"] = True
    
    st.sidebar.divider()
    st.sidebar.info("""
    **Pro-Tips for Stability:**
    1. Pastikan pencahayaan cukup.
    2. Hindari gerakan kamera yang terlalu mendadak (motion blur).
    3. Jika tracking hilang, klik tombol 'Redetect'.
    """)

    # WebRTC Streamer
    ctx = webrtc_streamer(
        key="lk-tracker",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        video_processor_factory=LucasKanadeProcessor,
        media_stream_constraints={
            "video": {
                "width": {"ideal": 640},
                "height": {"ideal": 480},
                "frameRate": {"ideal": 30}
            },
            "audio": False
        },
        async_processing=True, # Menghindari blocking UI/Network hang
    )

    # Sinkronisasi tombol reset UI dengan processor
    if ctx.video_processor and st.session_state.get("reset_flag"):
        ctx.video_processor.request_reset()
        st.session_state["reset_flag"] = False

if __name__ == "__main__":
    main()