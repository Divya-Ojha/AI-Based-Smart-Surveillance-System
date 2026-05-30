import streamlit as st
import cv2
from ultralytics import YOLO
from datetime import datetime
import tempfile
import time
import pandas as pd

from pymongo import MongoClient
from dotenv import load_dotenv
from urllib.parse import quote_plus
import os

# -------------------------------
# Load environment variables
# -------------------------------
load_dotenv()

raw_username = os.getenv("MONGO_USER")
raw_password = os.getenv("MONGO_PASS")
cluster = os.getenv("MONGO_CLUSTER")
db_name = os.getenv("DATABASE_NAME")

if not raw_username or not raw_password or not cluster or not db_name:
    raise ValueError("❌ Missing MongoDB credentials")

username = quote_plus(raw_username)
password = quote_plus(raw_password)

MONGO_URI = f"mongodb+srv://{username}:{password}@{cluster}/?retryWrites=true&w=majority"

# -------------------------------
# MongoDB Setup
# -------------------------------
client = MongoClient(MONGO_URI)
db = client[db_name]
collection = db["anomaly_logs"]

# -------------------------------
# Create Snapshots Folder
# -------------------------------
SNAPSHOT_DIR = "snapshots"
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

# -------------------------------
# Sidebar Mode
# -------------------------------
st.set_page_config(page_title="Smart Surveillance AI", layout="wide")
mode = st.sidebar.radio("Mode", ["Live Detection", "Dashboard"])

# ===============================
# DASHBOARD MODE
# ===============================
if mode == "Dashboard":
    st.title("📊 Detection Dashboard")

    data = list(collection.find().sort("timestamp", -1).limit(100))

    if not data:
        st.warning("No data found in MongoDB")
        st.stop()

    df = pd.DataFrame(data)

    if "_id" in df.columns:
        df.drop(columns=["_id"], inplace=True)

    # Metrics
    st.subheader("📌 Summary")

    total = len(df)
        # Clean data (handle old incorrect schema)
    def check_event(x, event_name):
        if isinstance(x, list):
            return event_name in x
        return False

    # Keep only valid rows (optional but recommended)
    df = df[df["events"].apply(lambda x: isinstance(x, list))]

    fire_count = df["events"].apply(lambda x: check_event(x, "Fire")).sum()
    smoke_count = df["events"].apply(lambda x: check_event(x, "Smoke")).sum()
    intrusion_count = df["events"].apply(lambda x: check_event(x, "Intrusion")).sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Logs", total)
    col2.metric("🔥 Fire", fire_count)
    col3.metric("💨 Smoke", smoke_count)
    col4.metric("🚨 Intrusion", intrusion_count)

    # Bar Chart
    st.subheader("📊 Event Distribution")

    chart_df = pd.DataFrame({
        "Fire": [fire_count],
        "Smoke": [smoke_count],
        "Intrusion": [intrusion_count]
    })

    st.bar_chart(chart_df)

    # Timeline
    st.subheader("📈 Detections Over Time")

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    timeline = df.groupby(df["timestamp"].dt.strftime("%H:%M:%S")).size()

    st.line_chart(timeline)

    # Logs table
    st.subheader("🧾 Recent Logs")
    st.dataframe(df)

    # Images
    st.subheader("🖼️ Snapshots")

    for i, row in df.head(5).iterrows():
        if "image_path" in row and os.path.exists(row["image_path"]):
            try:    
                st.image(row["image_path"], caption=row["events"])
            except:
                st.image(row["image_path"], caption=f'{row["events"]}')

    st.stop()

# ===============================
# LIVE DETECTION MODE
# ===============================

st.title("🚨 Smart Surveillance System")

st.sidebar.header("⚙️ Settings")

source = st.sidebar.radio("Source", ["Webcam", "Upload Video"])
conf_threshold = st.sidebar.slider("Confidence", 0.1, 1.0, 0.4, 0.05)
run = st.sidebar.button("▶ Start")
stop = st.sidebar.button("⏹ Stop")

if not run:
    st.stop()

# Load Models
@st.cache_resource
def load_models():
    fire_model = YOLO("best.pt")
    person_model = YOLO("yolov8n.pt")
    return fire_model, person_model

fire_model, person_model = load_models()

# Detection Function

def detect_all(frame, fire_model, person_model, conf):
    detections = []

    fire_results = fire_model(frame, conf=conf)
    person_results = person_model(frame, conf=conf)

    for r in fire_results:
        for box in r.boxes:
            label = fire_model.names[int(box.cls[0])]
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if label == "fire":
                detections.append(("Fire", confidence))
                cv2.rectangle(frame, (x1,y1),(x2,y2),(0,0,255),2)
                cv2.putText(frame, f"🔥 FIRE {confidence:.2f}", (x1,y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255),2)

            elif label == "smoke":
                detections.append(("Smoke", confidence))
                cv2.rectangle(frame, (x1,y1),(x2,y2),(128,128,128),2)
                cv2.putText(frame, f"💨 SMOKE {confidence:.2f}", (x1,y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128,128,128),2)

    for r in person_results:
        for box in r.boxes:
            label = person_model.names[int(box.cls[0])]
            confidence = float(box.conf[0])

            if label == "person":
                detections.append(("Intrusion", confidence))
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1,y1),(x2,y2),(255,0,0),2)
                cv2.putText(frame, f"🚨 INTRUSION {confidence:.2f}", (x1,y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0),2)

    return frame, detections

# Video setup
cap = cv2.VideoCapture(0) if source == "Webcam" else None

if source == "Upload Video":
    video_file = st.file_uploader("Upload Video", type=["mp4","avi","mov"])
    if video_file:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(video_file.read())
        cap = cv2.VideoCapture(tfile.name)

frame_placeholder = st.empty()
alert_placeholder = st.empty()

last_log_time = None
LOG_INTERVAL = 5

if cap is not None and cap.isOpened():
    while cap.isOpened():

        if stop:
            break

        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))

        frame, detections = detect_all(frame, fire_model, person_model, conf_threshold)

        current_time = datetime.now()

        if detections:
            alert_placeholder.error(f"{', '.join([e[0] for e in detections])} detected")
        else:
            alert_placeholder.empty()

        if detections:
            if last_log_time is None or (current_time - last_log_time).seconds >= LOG_INTERVAL:

                filename = f"alert_{current_time.strftime('%Y%m%d_%H%M%S')}.jpg"
                image_path = os.path.join(SNAPSHOT_DIR, filename)
                cv2.imwrite(image_path, frame)

                events = list(set([e[0] for e in detections]))
                avg_conf = sum([e[1] for e in detections]) / len(detections)
                max_conf = max([e[1] for e in detections])

                collection.insert_one({
                    "timestamp": current_time,
                    "events": events,
                    "avg_confidence": float(avg_conf),
                    "max_confidence": float(max_conf),
                    "total_detections": len(detections),
                    "image_path": image_path
                })

                last_log_time = current_time

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame, channels="RGB")

        time.sleep(0.01)

    cap.release()
