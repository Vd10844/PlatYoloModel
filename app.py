from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from ultralytics import YOLO
import cv2
import json
import mlflow
import tempfile
from pathlib import Path
from datetime import datetime
from typing import List, Dict

# -----------------------------
# Configuration
# -----------------------------
MODEL_PATH = r"D:\10844\Q4\Feb\PlatMap\Well_best.pt"
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

MLFLOW_EXPERIMENT = "plat_map_YOLOdetection"
mlflow.set_experiment(MLFLOW_EXPERIMENT)

CLASS_THRESHOLDS = {
    "Well": 0.25,
    "Road": 0.35
}

# -----------------------------
# Detector
# -----------------------------
class PlatMapDetector:
    def __init__(self, model_path: str):
        self.model = YOLO(model_path)
        self.class_names = self.model.names

    def detect(
        self,
        image_path: str,
        conf_threshold: float = 0.3,
        scales: List[int] = [640, 960, 1280],
        use_tta: bool = True,
    ):
        all_detections = []
        last_results = None

        for size in scales:
            results = self.model.predict(
                source=image_path,
                conf=conf_threshold,
                imgsz=size,
                augment=use_tta,
                verbose=False,
            )[0]

            last_results = results

            for box in results.boxes:
                cls = self.class_names[int(box.cls[0])]
                conf = float(box.conf[0])

                if conf >= CLASS_THRESHOLDS.get(cls, conf_threshold):
                    all_detections.append(
                        {
                            "class": cls,
                            "confidence": conf,
                            "bbox": box.xyxy[0].tolist(),
                            "scale": size,
                        }
                    )

        return all_detections, last_results

    @staticmethod
    def group_by_class(detections: List[Dict]):
        grouped = {}
        for det in detections:
            grouped.setdefault(det["class"], []).append(
                {
                    "confidence": det["confidence"],
                    "bbox": det["bbox"],
                }
            )
        return grouped

    @staticmethod
    def save_annotated(results, output_path: Path):
        annotated = results.plot()
        cv2.imwrite(str(output_path), annotated)

# -----------------------------
# FastAPI App
# -----------------------------
app = FastAPI(
    title="Plat Map Object Detection API",
    version="1.0.0",
)

detector = PlatMapDetector(MODEL_PATH)

# -----------------------------
# Routes
# -----------------------------
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}


@app.post("/detect")
def detect_objects(
    file: UploadFile = File(...),
    conf_threshold: float = 0.3,
):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid image file")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(file.file.read())
        image_path = tmp.name

    run_name = f"inference_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("conf_threshold", conf_threshold)
        mlflow.log_param("scales", [640, 960, 1280])
        mlflow.log_param("tta", True)
        mlflow.log_param("model_path", MODEL_PATH)

        detections, results = detector.detect(
            image_path=image_path,
            conf_threshold=conf_threshold,
        )

        grouped = detector.group_by_class(detections)

        # Metrics
        total_detections = len(detections)
        mlflow.log_metric("total_detections", total_detections)

        for cls, items in grouped.items():
            mlflow.log_metric(f"detections_{cls}", len(items))

        # Outputs
        base_name = Path(file.filename).stem
        json_path = OUTPUT_DIR / f"{base_name}_results2.json"
        img_path = OUTPUT_DIR / f"{base_name}_APIannotated.jpg"

        result_payload = {
            "image": file.filename,
            "timestamp": datetime.now().isoformat(),
            "summary": {
                "total_detections": total_detections,
                "by_class": {k: len(v) for k, v in grouped.items()},
            },
            "detections": grouped,
        }

        with open(json_path, "w") as f:
            json.dump(result_payload, f, indent=2)

        detector.save_annotated(results, img_path)

        # Log artifacts
        mlflow.log_artifact(str(json_path))
        mlflow.log_artifact(str(img_path))

    return JSONResponse(content=result_payload)


if __name__=="__main__":
    import uvicorn 
    uvicorn.run(app,host="localhost",port=8000)