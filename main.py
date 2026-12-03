"""
Face Attendance System - main.py
Requires: pip install insightface onnxruntime opencv-python numpy scipy
Uses box.py for YuNet detection + 5-point affine alignment (112x112).
"""
import csv
import json
import os
import pickle
import sys
import time
import tkinter as tk
from datetime import datetime

import cv2
import numpy as np

# Make sure `import box` works when run from any cwd
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import box  # provides box.align_face(frame, face_data) -> 112x112 BGR numpy array

# ---- Config ----
DB_PATH = os.path.join(BASE_DIR, "database.pkl")
EMAIL_DB_PATH = os.path.join(BASE_DIR, "students_emails.json")
LOG_PATH = os.path.join(BASE_DIR, "attendance_log.csv")
YUNET_PATH = os.path.join(BASE_DIR, "face_detection_yunet_2023mar.onnx")

SIM_THRESHOLD = 0.55
NUM_ENROLL_FACES = 10
SAMPLE_INTERVAL = 0.5  # seconds -> ~2 FPS


# ---- Math ----
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity in [-1, 1]. Works on unnormalized vectors."""
    a = np.asarray(a, dtype=np.float32).flatten()
    b = np.asarray(b, dtype=np.float32).flatten()
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def l2_normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).flatten()
    n = np.linalg.norm(v)
    if n == 0:
        return v
    return (v / n).astype(np.float32)


# ---- Storage ----
def load_db() -> dict:
    if not os.path.exists(DB_PATH):
        return {}
    try:
        with open(DB_PATH, "rb") as f:
            db = pickle.load(f)
            return db if isinstance(db, dict) else {}
    except Exception:
        return {}


def save_db(db: dict) -> None:
    with open(DB_PATH, "wb") as f:
        pickle.dump(db, f)


def load_email_db() -> dict:
    """Load the students_emails.json contact database. Returns {} if missing/invalid."""
    if not os.path.exists(EMAIL_DB_PATH):
        return {}
    try:
        with open(EMAIL_DB_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_email_db(data: dict) -> None:
    """Persist the students_emails.json contact database."""
    with open(EMAIL_DB_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def log_attendance(name: str, klass: str) -> None:
    is_new = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(["Timestamp", "Name", "Class"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), name, klass])


def make_key(name: str, klass: str) -> str:
    return f"{name.strip()}_{klass.strip()}"


def split_key(key: str):
    # Name itself may contain underscores -> split on last one
    if "_" in key:
        name, klass = key.rsplit("_", 1)
        return name, klass
    return key, ""


# ---- InsightFace (lazy singleton) ----
_face_app = None


def get_face_app():
    """Lazily create InsightFace FaceAnalysis app. Downloads buffalo_l on first run."""
    global _face_app
    if _face_app is not None:
        return _face_app
    try:
        from insightface.app import FaceAnalysis
    except ImportError as e:
        raise RuntimeError(
            "insightface is not installed. Run: pip install insightface onnxruntime"
        ) from e
    _face_app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    _face_app.prepare(ctx_id=0, det_size=(640, 640))
    return _face_app


def get_embedding(face_crop_112x112: np.ndarray) -> np.ndarray:
    """
    Extract 512D normalized embedding from an already-aligned 112x112 BGR crop.
    Prefers the recognition model directly (no second detection pass),
    falls back to app.get() if needed.
    """
    app = get_face_app()
    img = np.asarray(face_crop_112x112)
    if img.shape[:2] != (112, 112):
        img = cv2.resize(img, (112, 112))

    # Fast path: recognition model directly
    try:
        rec = None
        if hasattr(app, "models") and isinstance(app.models, dict):
            rec = app.models.get("recognition")
        if rec is not None and hasattr(rec, "get_feat"):
            feat = rec.get_feat(img).flatten()
            return l2_normalize(feat)
    except Exception:
        pass  # fall through to app.get()

    # Fallback: full pipeline (it will re-detect inside the 112x112 crop)
    faces = app.get(img)
    if not faces:
        raise RuntimeError("InsightFace found no face in the aligned crop.")
    emb = getattr(faces[0], "normed_embedding", None)
    if emb is None:
        emb = getattr(faces[0], "embedding", None)
    if emb is None:
        raise RuntimeError("InsightFace face object has no embedding.")
    return l2_normalize(np.asarray(emb, dtype=np.float32))


# ---- Webcam / YuNet helpers (reuse box.align_face) ----
def open_camera():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")
    ret, frame = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError("Could not read from webcam.")
    h, w = frame.shape[:2]
    detector = cv2.FaceDetectorYN.create(
        model=YUNET_PATH,
        config="",
        input_size=(w, h),
        score_threshold=0.7,
    )
    return cap, detector


def _detect_first_face(detector, frame):
    _, faces = detector.detect(frame)
    if faces is None or len(faces) == 0:
        return None
    return faces[0]


def collect_aligned_faces(num_faces=NUM_ENROLL_FACES, sample_interval=SAMPLE_INTERVAL):
    """
    Open webcam, yield/collect `num_faces` valid 112x112 aligned crops.
    Samples at ~2 FPS (one save every `sample_interval` seconds).
    Press 'q' in the preview window to cancel (returns what was collected).
    """
    cap, detector = open_camera()
    crops = []
    last_save = 0.0
    print(f"Collecting {num_faces} face samples... Press 'q' to cancel.")
    try:
        while len(crops) < num_faces:
            ret, frame = cap.read()
            if not ret:
                break
            face_data = _detect_first_face(detector, frame)
            display = frame.copy()

            if face_data is not None:
                # Draw box + 5 landmarks for feedback
                b = list(map(int, face_data[:4]))
                cv2.rectangle(display, (b[0], b[1]),
                              (b[0] + b[2], b[1] + b[3]), (0, 255, 0), 2)
                for i in range(5):
                    px = int(face_data[4 + i * 2])
                    py = int(face_data[5 + i * 2])
                    cv2.circle(display, (px, py), 3, (0, 0, 255), -1)

                now = time.time()
                if now - last_save >= sample_interval:
                    try:
                        aligned = box.align_face(frame, face_data)
                    except Exception:
                        aligned = None
                    if aligned is not None and aligned.shape[:2] == (112, 112):
                        crops.append(aligned.copy())
                        last_save = now
                        cv2.imshow("Enroll Preview (112x112)", aligned)

            cv2.putText(display, f"Samples: {len(crops)}/{num_faces} (q=cancel)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Enrollment - Webcam", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return crops


def capture_single_face(timeout_sec=60):
    """
    Open webcam and wait for a valid 112x112 aligned crop.
    Press 'q' to cancel (returns None).
    """
    cap, detector = open_camera()
    start = time.time()
    result = None
    print("Looking for face... Press 'q' to cancel.")
    try:
        while time.time() - start < timeout_sec:
            ret, frame = cap.read()
            if not ret:
                break
            face_data = _detect_first_face(detector, frame)
            display = frame.copy()
            if face_data is not None:
                b = list(map(int, face_data[:4]))
                cv2.rectangle(display, (b[0], b[1]),
                              (b[0] + b[2], b[1] + b[3]), (0, 255, 0), 2)
                for i in range(5):
                    px = int(face_data[4 + i * 2])
                    py = int(face_data[5 + i * 2])
                    cv2.circle(display, (px, py), 3, (0, 0, 255), -1)
                try:
                    aligned = box.align_face(frame, face_data)
                except Exception:
                    aligned = None
                if aligned is not None and aligned.shape[:2] == (112, 112):
                    result = aligned.copy()
                    cv2.imshow("Captured (112x112)", aligned)
                    cv2.waitKey(500)
                    break
            cv2.imshow("Check Attendance - Webcam (q=cancel)", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                result = None
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return result


# ---- Core flows (GUI-independent, testable) ----
def enroll_student(name: str, klass: str, crops, email: str = "") -> np.ndarray:
    """Average a list of 112x112 crops into one normalized master embedding and save it.

    Alongside the embedding in database.pkl, the student's contact metadata is
    persisted to students_emails.json keyed by make_key(name, klass).
    """
    if len(crops) < NUM_ENROLL_FACES:
        raise ValueError(f"Only {len(crops)} valid face(s) captured, need {NUM_ENROLL_FACES}.")
    embs = [get_embedding(c) for c in crops]
    master = np.mean(np.stack(embs), axis=0).astype(np.float32)
    master = l2_normalize(master)
    db = load_db()
    db[make_key(name, klass)] = master
    save_db(db)
    # Persist contact metadata alongside the embedding.
    email_db = load_email_db()
    email_db[make_key(name, klass)] = {
        "name": name.strip(),
        "class": klass.strip(),
        "email": email.strip(),
    }
    save_email_db(email_db)
    return master


def identify_student(live_emb: np.ndarray):
    """Return (key, name, klass, score) of best match, or (None, None, None, best_score)."""
    db = load_db()
    if not db:
        return None, None, None, 0.0
    best_key, best_score = None, -2.0
    for k, stored in db.items():
        s = cosine_similarity(live_emb, stored)
        if s > best_score:
            best_key, best_score = k, s
    if best_key is None:
        return None, None, None, best_score
    name, klass = split_key(best_key)
    return best_key, name, klass, best_score


# ---- GUI ----
class AttendanceApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Face Attendance")
        root.geometry("380x330")
        root.resizable(False, False)

        tk.Label(root, text="Name:").pack(pady=(15, 0))
        self.name_entry = tk.Entry(root, width=35)
        self.name_entry.pack()

        tk.Label(root, text="Class:").pack(pady=(8, 0))
        self.class_entry = tk.Entry(root, width=35)
        self.class_entry.pack()

        tk.Label(root, text="Email:").pack(pady=(8, 0))
        self.email_entry = tk.Entry(root, width=35)
        self.email_entry.pack()

        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=15)
        tk.Button(btn_frame, text="Sign Up", width=15, command=self.on_signup).pack(side="left", padx=5)
        tk.Button(btn_frame, text="Check Attendance", width=15, command=self.on_check).pack(side="left", padx=5)

        self.status = tk.Label(root, text="Ready.", wraplength=340, fg="black")
        self.status.pack(pady=5)

    def set_status(self, msg, ok=None):
        color = "black" if ok is None else ("green" if ok else "red")
        self.status.config(text=msg, fg=color)
        self.root.update()

    def get_inputs(self):
        name = self.name_entry.get().strip()
        klass = self.class_entry.get().strip()
        email = self.email_entry.get().strip()
        return name, klass, email

    def on_signup(self):
        name, klass, email = self.get_inputs()
        if not name or not klass or not email:
            self.set_status("Error: Name, Class, and Email must not be empty.", ok=False)
            return
        if "@" not in email or "." not in email:
            self.set_status("Error: Please enter a valid email address.", ok=False)
            return
        self.set_status(f"Capturing 10 samples for {name}... Look at camera. (q=cancel)")
        try:
            crops = collect_aligned_faces(NUM_ENROLL_FACES, SAMPLE_INTERVAL)
        except Exception as e:
            self.set_status(f"Camera error: {e}", ok=False)
            return
        if len(crops) < NUM_ENROLL_FACES:
            self.set_status(f"Enrollment cancelled/failed: got {len(crops)}/10 faces.", ok=False)
            return
        self.set_status("Computing embedding...")
        try:
            enroll_student(name, klass, crops, email)
        except Exception as e:
            self.set_status(f"Enrollment failed: {e}", ok=False)
            return
        # Clear input fields once enrollment finishes.
        self.name_entry.delete(0, tk.END)
        self.class_entry.delete(0, tk.END)
        self.email_entry.delete(0, tk.END)
        self.set_status(f"Enrolled {name} ({klass}) successfully. Email saved.", ok=True)

    def on_check(self):
        self.set_status("Capturing face... Look at camera. (q=cancel)")
        try:
            crop = capture_single_face()
        except Exception as e:
            self.set_status(f"Camera error: {e}", ok=False)
            return
        if crop is None:
            self.set_status("No face captured.", ok=False)
            return
        self.set_status("Matching...")
        try:
            live_emb = get_embedding(crop)
        except Exception as e:
            self.set_status(f"Embedding failed: {e}", ok=False)
            return
        key, name, klass, score = identify_student(live_emb)
        if key is not None and score >= SIM_THRESHOLD:
            try:
                log_attendance(name, klass)
            except Exception as e:
                self.set_status(f"Match {name} ({score:.2f}) but log failed: {e}", ok=False)
                return
            self.set_status(f"Welcome {name} ({klass})! Score: {score:.2f}", ok=True)
        else:
            self.set_status(
                f"Unknown Student / Not Signed Up (best score: {score:.2f}).", ok=False
            )


def main():
    root = tk.Tk()
    AttendanceApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
