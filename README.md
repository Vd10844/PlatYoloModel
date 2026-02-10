# Plat Map Detection API

A **production-grade baseline FastAPI service** for detecting objects on plat maps using a YOLO model.

This repository is designed to be:

* Easy to run for first-time users
* Cleanly structured for production deployment
* A solid foundation for future, higher-value post-processing and survey intelligence

---

## What This API Does

* Loads a trained YOLO model once at startup
* Accepts plat map images via a REST API
* Runs multi-scale object detection
* Returns structured JSON results
* Saves annotated images and logs runs with MLflow

**Important:**
This is a *baseline detection service*. It does **not** yet perform advanced post-processing such as deduplication, spatial reasoning, or survey-rule enforcement.

---

## Tech Stack

* **FastAPI** – REST API
* **Ultralytics YOLO** – Object detection
* **MLflow** – Experiment & artifact tracking
* **OpenCV** – Image handling

---

## Project Structure

```
.
├── app.py                # FastAPI application
├── Well_best.pt           # Trained YOLO model
├── output/               # Annotated images & JSON results
├── requirements.txt
└── README.md
```

---

## Requirements

* Python 3.9+
* GPU recommended (CUDA) but not required

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

---

## Running the API

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

Once running:

* API: `http://localhost:8000`
* Swagger UI: `http://localhost:8000/docs`

---

## Health Check

```http
GET /health
```

Response:

```json
{
  "status": "ok",
  "model_loaded": true
}
```

---

## Object Detection Endpoint

```http
POST /detect
```

### Request

* **Form-data**

  * `file`: plat map image (PNG/JPG)
  * `conf_threshold` (optional): default `0.3`

### Response (Example)

```json
{
  "image": "sample_plat.jpg",
  "timestamp": "2026-02-09T12:30:00",
  "summary": {
    "total_detections": 42,
    "by_class": {
      "lot_number": 12,
      "bearing_value": 15,
      "distance_value": 15
    }
  },
  "detections": {
    "lot_number": [...],
    "bearing_value": [...]
  }
}
```

Annotated images and JSON outputs are saved to the `output/` directory.

---

## MLflow Tracking

This service automatically logs:

* Inference parameters
* Detection counts
* Output artifacts (JSON + annotated image)

Start MLflow UI:

```bash
mlflow ui
```

Then open:

```
http://localhost:5000
```

---

## Production Notes

This API is production-structured but intentionally **minimal**.

Planned future enhancements include:

* Cross-scale deduplication
* Spatial reasoning with plat geometry
* Survey-rule enforcement
* Human-in-the-loop review

These will be released as higher-value variants built on top of this baseline.

---

## License

MIT License

---

## Disclaimer

This software provides **computer vision detections only**.
It does not replace professional surveying judgment or legal verification.
