import os
import pathlib
import secrets
import cv2
from flask import Flask, render_template, Response, request, send_from_directory, flash, redirect, url_for
from werkzeug.exceptions import NotFound
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import gdown
#-----
# ── App setup ──────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR      = pathlib.Path(__file__).parent
MODEL_PATH    = BASE_DIR / "model" / "best.pt"
if not MODEL_PATH.exists():
    os.makedirs(BASE_DIR / "model", exist_ok=True)
    downloaded = gdown.download(
        "https://drive.google.com/uc?id=1csAZhzCr6qagd2XkE6gzE7kCHnUnWKA9",
        str(MODEL_PATH),
        quiet=False
    )
    if not downloaded or not MODEL_PATH.is_file():
        raise RuntimeError("Could not download model/best.pt. See the setup instructions in README.md.")

UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
OUTPUT_FOLDER = BASE_DIR / "static" / "outputs"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ── Load model once ────────────────────────────────────────────────────────────
model = YOLO(str(MODEL_PATH))

# ── Allowed extensions ─────────────────────────────────────────────────────────
ALLOWED_IMAGES = {"jpg", "jpeg", "png", "webp", "bmp"}
ALLOWED_VIDEOS = {"mp4", "avi", "mov", "mkv"}

def allowed(filename, allowed_set):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_set

# ── Webcam stream generator ────────────────────────────────────────────────────
def generate_frames():
    cap = cv2.VideoCapture(0)
    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            results = model(frame, conf=0.5, verbose=False)
            for r in results:
                frame = r.plot()

            ret, buffer = cv2.imencode(".jpg", frame)
            if not ret:
                continue

            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")
    finally:
        cap.release()

# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


def upload_filename(filename):
    stem, extension = filename.rsplit(".", 1)
    return f"{secure_filename(stem) or 'upload'}.{extension.lower()}"


def validate_upload(allowed_extensions, invalid_type_message):
    if "file" not in request.files:
        flash("No file part in the request.")
        return None

    file = request.files["file"]

    if file.filename == "":
        flash("No file selected.")
        return None

    if not allowed(file.filename, allowed_extensions):
        flash(invalid_type_message)
        return None

    return file


@app.route("/detect/image", methods=["POST"])
def detect_image():
    file = validate_upload(ALLOWED_IMAGES, "Invalid file type. Please upload a JPG, PNG, WEBP, or BMP image.")
    if file is None:
        return redirect(url_for("index"))

    filename = upload_filename(file.filename)
    in_path  = UPLOAD_FOLDER / filename
    out_path = OUTPUT_FOLDER / filename

    try:
        file.save(str(in_path))
        results = model(str(in_path))
        for result in results:
            if not cv2.imwrite(str(out_path), result.plot()):
                raise OSError("Could not write image output")
    except Exception:
        app.logger.exception("Image detection failed")
        flash("Image detection failed. Check that the file is a readable image.")
        return redirect(url_for("index"))

    return render_template("index.html", image="outputs/" + filename)


@app.route("/detect/video", methods=["POST"])
def detect_video():
    file = validate_upload(ALLOWED_VIDEOS, "Invalid file type. Please upload a MP4, AVI, MOV, or MKV video.")
    if file is None:
        return redirect(url_for("index", mode="video"))

    filename = upload_filename(file.filename)
    in_path  = UPLOAD_FOLDER / filename
    out_name = f"out_{pathlib.Path(filename).stem}.webm"
    out_path = OUTPUT_FOLDER / out_name

    cap = cv2.VideoCapture()
    writer = cv2.VideoWriter()
    try:
        file.save(str(in_path))
        if not cap.open(str(in_path)):
            flash("Could not open video file.")
            return redirect(url_for("index", mode="video"))

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not writer.open(str(out_path), cv2.VideoWriter_fourcc(*"VP80"),
                           fps if fps > 0 else 25, (width, height)):
            raise OSError("Could not open the WebM output for writing")

        has_frames = False
        while True:
            success, frame = cap.read()
            if not success:
                break
            for result in model(frame, verbose=False):
                writer.write(result.plot())
                has_frames = True
        if not has_frames:
            raise ValueError("Video contained no readable frames")
    except Exception:
        app.logger.exception("Video detection failed")
        flash("Video processing failed. Check that the file is a readable video.")
        return redirect(url_for("index", mode="video"))
    finally:
        cap.release()
        writer.release()

    return render_template("index.html", video="outputs/" + out_name)


@app.route("/download/<filename>")
def download(filename):
    try:
        return send_from_directory(OUTPUT_FOLDER, filename, as_attachment=True)
    except NotFound:
        flash("File not found.")
        return redirect(url_for("index"))


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=False)
