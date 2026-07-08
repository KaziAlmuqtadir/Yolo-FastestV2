"""
Flask API for the trained Yolo-FastestV2 model.

Upload an image and get back object detections/counts, or a visualized
(boxes-drawn) image. Two modes, controlled by the "tile" form field
(defaults to true):

- tile=true: images larger than the model's input size (512x512) are
  automatically split into chunks with ~20% overlap, matching how the
  training patches were cut. Each chunk is scored independently, then all
  chunks' detections are merged and deduplicated (a global per-class NMS
  pass) before computing totals -- so an object sitting in the overlap band
  between two tiles is counted once, not twice.
- tile=false: no chunking. The whole upload is resized to the model's input
  size and scored in a single pass -- use this when the upload is already a
  single patch-sized image rather than a large scan.

Run:
    python api/app.py
Web UI: open http://127.0.0.1:9000/ in a browser (upload + checkbox + results).
Postman: POST to http://127.0.0.1:9000/predict (JSON) or /visualize (PNG image),
Body > form-data, key "image" set to type File, value = an image from disk.
Optional form fields: "tile" (true/false, default true), "conf", "iou" (float
threshold overrides), "overlap" (int, pixel overlap between tiles, default 102).
"""

import base64
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file

from api.inference import load_model, run_inference, visualize

app = Flask(__name__)

print("[api] Loading model...")
_loaded = load_model()
print(f"[api] Weights: {_loaded.weights_path}")
print(f"[api] Classes: {_loaded.class_names}")
print(
    f"[api] Input size: {_loaded.cfg['width']}x{_loaded.cfg['height']}, "
    f"device={_loaded.device}"
)


def _read_uploaded_image():
    """Pull the 'image' file field out of the request and decode it.

    Returns (image_bgr, error_response) -- exactly one of the two is None.
    """
    if "image" not in request.files:
        return None, (
            jsonify(error="Missing 'image' file field in form-data body"),
            400,
        )

    file = request.files["image"]
    if file.filename == "":
        return None, (jsonify(error="Empty file for 'image' field"), 400)

    data = np.frombuffer(file.read(), dtype=np.uint8)
    image_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image_bgr is None:
        return None, (
            jsonify(error="Could not decode 'image' -- is it a valid image file?"),
            400,
        )

    return image_bgr, None


def _optional_float(name):
    value = request.form.get(name)
    return float(value) if value not in (None, "") else None


def _optional_int(name, default):
    value = request.form.get(name)
    return int(value) if value not in (None, "") else default


def _optional_bool(name, default):
    value = request.form.get(name)
    if value in (None, ""):
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        status="ok",
        weights=_loaded.weights_path,
        classes=_loaded.class_names,
        input_size=f"{_loaded.cfg['width']}x{_loaded.cfg['height']}",
        device=str(_loaded.device),
    )


@app.route("/predict", methods=["POST"])
def predict():
    image_bgr, error = _read_uploaded_image()
    if error:
        return error

    try:
        report = run_inference(
            _loaded,
            image_bgr,
            overlap=_optional_int("overlap", 102),
            conf_thres=_optional_float("conf"),
            iou_thres=_optional_float("iou"),
            tile=_optional_bool("tile", True),
        )
    except ValueError as e:
        return jsonify(error=str(e)), 400

    # Optional: embed the visualization directly in the JSON response (base64
    # PNG) so a single request can drive both stats and image display -- used
    # by the web UI to avoid running inference twice.
    if _optional_bool("visualize", False):
        annotated = visualize(image_bgr, report)
        ok, buf = cv2.imencode(".png", annotated)
        if ok:
            report["visualization_png_base64"] = base64.b64encode(buf.tobytes()).decode("ascii")

    return jsonify(report)


@app.route("/visualize", methods=["POST"])
def visualize_route():
    image_bgr, error = _read_uploaded_image()
    if error:
        return error

    try:
        report = run_inference(
            _loaded,
            image_bgr,
            overlap=_optional_int("overlap", 102),
            conf_thres=_optional_float("conf"),
            iou_thres=_optional_float("iou"),
            tile=_optional_bool("tile", True),
        )
    except ValueError as e:
        return jsonify(error=str(e)), 400

    annotated = visualize(image_bgr, report)
    ok, buf = cv2.imencode(".png", annotated)
    if not ok:
        return jsonify(error="Failed to encode visualization"), 500

    return send_file(io.BytesIO(buf.tobytes()), mimetype="image/png")


if __name__ == "__main__":
    # Default port 5000 collides with macOS's AirPlay Receiver on many Macs;
    # override with PORT=5001 (or disable AirPlay Receiver in System Settings).
    port = int(os.environ.get("PORT", 9000))
    app.run(host="0.0.0.0", port=port, debug=False)
