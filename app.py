"""
Gold Packet Counter - Flask backend

Serves the frontend and exposes:
    POST /predict
        -> { "success": true, "count": 24, "detections": [...] }

    GET /health
        -> model status

The model is a torchvision Mask R-CNN.
"""

import os
import threading

import cv2
import numpy as np
import torch
import torchvision

from flask import Flask, jsonify, request, send_from_directory
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor


# ===============================================================
# SETTINGS
# ===============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    os.path.join(BASE_DIR, "models", "mask_rcnn_gold_packets.pth")
)

# Background + gold packet
NUM_CLASSES = int(os.environ.get("NUM_CLASSES", 2))

# Only detections above this confidence are displayed/count
SCORE_THRESHOLD = float(os.environ.get("SCORE_THRESHOLD", 0.5))

MAX_UPLOAD_MB = 10

ALLOWED_EXTENSIONS = {
    "jpg",
    "jpeg",
    "png"
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ===============================================================
# FLASK APP
# ===============================================================

app = Flask(__name__, static_folder=None)

app.config["MAX_CONTENT_LENGTH"] = (
    MAX_UPLOAD_MB * 1024 * 1024
)


# ===============================================================
# GLOBAL MODEL VARIABLES
# ===============================================================

model = None
model_error = None

# One inference at a time is enough for this project
model_lock = threading.Lock()


# ===============================================================
# BUILD MODEL
# ===============================================================

def build_model(num_classes):
    """
    Build the same Mask R-CNN architecture used during training.
    """

    net = torchvision.models.detection.maskrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None
    )

    # -------------------------------
    # Bounding box predictor
    # -------------------------------

    in_features = (
        net.roi_heads.box_predictor.cls_score.in_features
    )

    net.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        num_classes
    )

    # -------------------------------
    # Mask predictor
    # -------------------------------

    in_channels = (
        net.roi_heads.mask_predictor.conv5_mask.in_channels
    )

    net.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_channels,
        256,
        num_classes
    )

    return net


# ===============================================================
# LOAD MODEL
# ===============================================================

def load_model():

    global model
    global model_error

    if not os.path.isfile(MODEL_PATH):

        model_error = (
            f"Model weights not found at {MODEL_PATH}. "
            "Please place the trained .pth file in the models folder."
        )

        print("[WARN]", model_error)

        return

    try:

        print("[INFO] Loading Mask R-CNN model...")

        net = build_model(NUM_CLASSES)

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=False
        )

        # Support both:
        # 1. raw state_dict
        # 2. checkpoint containing model_state_dict

        if isinstance(checkpoint, dict):

            state = checkpoint.get(
                "model_state_dict",
                checkpoint
            )

        else:

            state = checkpoint

        net.load_state_dict(state)

        net.to(DEVICE)

        net.eval()

        model = net

        model_error = None

        print(
            f"[OK] Model loaded from {MODEL_PATH}"
        )

        print(
            f"[OK] Device: {DEVICE}"
        )

        print(
            f"[OK] Score threshold: {SCORE_THRESHOLD}"
        )

    except Exception as exc:

        model_error = (
            f"Could not load model: {exc}"
        )

        print(
            "[ERROR]",
            model_error
        )


# ===============================================================
# DETECTION
# ===============================================================

def detect_gold_packets(image_bgr):
    """
    Run Mask R-CNN and return bounding boxes
    for all detections above SCORE_THRESHOLD.
    """

    # Convert BGR -> RGB
    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    # Convert image to PyTorch tensor
    tensor = (
        torch.from_numpy(image_rgb)
        .permute(2, 0, 1)
        .float()
        / 255.0
    )

    # Run inference
    with model_lock:

        with torch.inference_mode():

            output = model(
                [tensor.to(DEVICE)]
            )[0]

    # Get predictions
    boxes = output["boxes"].cpu().numpy()

    scores = output["scores"].cpu().numpy()

    detections = []

    # Process every detection
    for box, score in zip(boxes, scores):

        if score >= SCORE_THRESHOLD:

            x1, y1, x2, y2 = box.astype(int)

            detections.append({

                "x1": int(x1),

                "y1": int(y1),

                "x2": int(x2),

                "y2": int(y2),

                "score": float(score)

            })

    return detections


# ===============================================================
# ERROR RESPONSE
# ===============================================================

def error_response(message, status):

    return jsonify({
        "success": False,
        "message": message
    }), status


# ===============================================================
# PREDICT ROUTE
# ===============================================================

@app.route("/predict", methods=["POST"])
def predict():

    # Check model
    if model is None:

        return error_response(
            model_error or "Model is not loaded.",
            503
        )

    # Get uploaded file
    file = request.files.get("image")

    if file is None or file.filename == "":

        return error_response(
            "No image received.",
            400
        )

    # Check extension
    extension = (
        file.filename.rsplit(".", 1)[-1].lower()
        if "." in file.filename
        else ""
    )

    if extension not in ALLOWED_EXTENSIONS:

        return error_response(
            "Invalid file format. Please upload a JPG, JPEG, or PNG image.",
            400
        )

    # Read image
    data = np.frombuffer(
        file.read(),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        data,
        cv2.IMREAD_COLOR
    )

    if image is None:

        return error_response(
            "The file could not be read as an image.",
            400
        )

    # Run detection
    try:

        detections = detect_gold_packets(
            image
        )

    except Exception:

        app.logger.exception(
            "Inference failed"
        )

        return error_response(
            "Unable to process image.",
            500
        )

    # Return count + bounding boxes
    return jsonify({

        "success": True,

        "count": len(detections),

        "detections": detections

    })


# ===============================================================
# HEALTH CHECK
# ===============================================================

@app.route("/health")
def health():

    return jsonify({

        "model_loaded": model is not None,

        "device": str(DEVICE),

        "score_threshold": SCORE_THRESHOLD,

        "message": model_error

    })


# ===============================================================
# FILE SIZE ERROR
# ===============================================================

@app.errorhandler(413)
def too_large(_):

    return error_response(
        "File size exceeds the 10 MB limit. Please select a smaller image.",
        413
    )


# ===============================================================
# FRONTEND
# ===============================================================

@app.route("/")
def index():

    return send_from_directory(
        BASE_DIR,
        "index.html"
    )


@app.route("/css/<path:filename>")
def css(filename):

    return send_from_directory(
        os.path.join(BASE_DIR, "css"),
        filename
    )


@app.route("/js/<path:filename>")
def js(filename):

    return send_from_directory(
        os.path.join(BASE_DIR, "js"),
        filename
    )


# ===============================================================
# START SERVER
# ===============================================================

if __name__ == "__main__":

    load_model()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )