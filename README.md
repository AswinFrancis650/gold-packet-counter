# Gold Packet Counter

## Folder layout
    app.py                  Flask backend (serves the page + POST /predict)
    requirements.txt        Python packages
    index.html, css/, js/   Frontend
    models/                 Put mask_rcnn_gold_packets.pth here

## Option 1: Frontend only (dummy count)
Open index.html in a browser. `USE_BACKEND` in js/script.js is false.

## Option 2: With the Flask backend
1. pip install -r requirements.txt
2. Copy your trained weights to models/mask_rcnn_gold_packets.pth
3. In js/script.js set: const USE_BACKEND = true;
4. python app.py
5. Open http://127.0.0.1:5000

Check http://127.0.0.1:5000/health to see whether the model loaded.

## Settings in app.py (or environment variables)
NUM_CLASSES (default 2, includes background), SCORE_THRESHOLD (default 0.5), MODEL_PATH.
