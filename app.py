import threading
import time
from pathlib import Path

import av
import cv2
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer
from ultralytics import YOLO

st.set_page_config(page_title="Smart Security System", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {padding: 1.4rem 1.6rem; border-radius: 16px; background: linear-gradient(120deg,#14213d,#243b64); color: white; margin-bottom: 1rem;}
.hero h1 {margin:0; font-size:2rem;}
.hero p {margin:.4rem 0 0; opacity:.85;}
.metric-card {padding: 1rem; border:1px solid rgba(128,128,128,.25); border-radius:12px;}
</style>
<div class="hero">
<h1>🛡️ Smart Security System</h1>
<p>Minor Project Demonstration · YOLO Person Detection · Haar Cascade Face Detection</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    model = YOLO("yolov8n.pt")
    cascade_file = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_file)
    return model, cascade

class SecurityProcessor(VideoProcessorBase):
    def __init__(self):
        self.lock = threading.Lock()
        self.model, self.face_cascade = load_models()
        self.confidence = 0.45
        self.person_count = 0
        self.face_count = 0
        self.emergency = False
        self.last_event = "Waiting for camera"
        self.last_event_time = None

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        try:
            results = self.model.predict(image, conf=self.confidence, verbose=False)
            persons = 0
            faces_total = 0
            suspicious = False

            for result in results:
                if result.boxes is None:
                    continue
                for box in result.boxes:
                    cls_id = int(box.cls[0].item())
                    score = float(box.conf[0].item())
                    if cls_id != 0:
                        continue

                    persons += 1
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
                    roi = image[y1:y2, x1:x2]

                    face_count = 0
                    if roi.size:
                        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                        faces = self.face_cascade.detectMultiScale(
                            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
                        )
                        face_count = len(faces)
                    faces_total += face_count

                    no_face = face_count == 0
                    suspicious = suspicious or no_face
                    label = f"Person {score:.2f}" + (" | NO FACE" if no_face else "")
                    color = (0, 0, 255) if no_face else (0, 200, 0)
                    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(image, label, (x1, max(25, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            with self.lock:
                self.person_count = persons
                self.face_count = faces_total
                self.emergency = suspicious
                if suspicious:
                    self.last_event = "Person detected without a visible face"
                    self.last_event_time = time.strftime("%H:%M:%S")
                elif persons:
                    self.last_event = "Person detected"
                    self.last_event_time = time.strftime("%H:%M:%S")
                else:
                    self.last_event = "No person detected"

            status = "EMERGENCY" if suspicious else "NORMAL"
            color = (0, 0, 255) if suspicious else (0, 200, 0)
            cv2.putText(image, f"MODE: {status}", (18, 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            cv2.putText(image, f"PERSONS: {persons}  FACES: {faces_total}", (18, 68),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        except Exception as exc:
            cv2.putText(image, "Detection error - check model/network", (18, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            with self.lock:
                self.last_event = f"Detection error: {str(exc)[:80]}"

        return av.VideoFrame.from_ndarray(image, format="bgr24")

st.sidebar.header("Project controls")
confidence = st.sidebar.slider("YOLO confidence threshold", 0.10, 0.90, 0.45, 0.05)
st.sidebar.caption("The first launch downloads the YOLOv8n model. Allow a little time.")
st.sidebar.markdown("---")
st.sidebar.write("**Project by:** Karan Chauhan")
st.sidebar.write("**Technology:** Python · OpenCV · YOLOv8 · Haar Cascade")

st.subheader("Live monitoring")
st.info("Allow camera access when your browser asks. Use HTTPS deployment for camera access.")
ctx = webrtc_streamer(
    key="smart-security-camera",
    mode=WebRtcMode.SENDRECV,
    video_processor_factory=SecurityProcessor,
    media_stream_constraints={"video": True, "audio": False},
    async_processing=True,
)

if ctx.video_processor:
    ctx.video_processor.confidence = confidence
    processor = ctx.video_processor
    with processor.lock:
        persons = processor.person_count
        faces = processor.face_count
        emergency = processor.emergency
        event = processor.last_event
        event_time = processor.last_event_time

    st.markdown("### Monitoring status")
    c1, c2, c3 = st.columns(3)
    c1.metric("Persons detected", persons)
    c2.metric("Faces detected", faces)
    c3.metric("System mode", "EMERGENCY" if emergency else "NORMAL")
    if emergency:
        st.error("⚠️ ALERT: A detected person region has no visible face. This is a demo rule, not a reliable threat assessment.")
    else:
        st.success("System is operating in NORMAL mode.")
    st.caption(f"Latest event: {event}" + (f" · {event_time}" if event_time else ""))
else:
    st.warning("Start the camera above to begin live monitoring.")

with st.expander("About this project"):
    st.write("""
    This browser-based demonstration adapts the desktop project described in the synopsis.
    It uses YOLOv8n to detect people and OpenCV Haar Cascade to look for a visible face
    inside each detected person region. The demo marks a region as EMERGENCY when no face
    is detected. This simple rule can produce false alarms and must not be used as a real
    security or identity-verification system.
    """)
    st.write("Original desktop-only features such as macOS `afplay`, terminal commands and local JSON event files are not used in this browser deployment.")
