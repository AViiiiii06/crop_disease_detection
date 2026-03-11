import os
import uuid
import cv2
import numpy as np

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from keras.models import load_model
from ultralytics import YOLO

from groq_inference import plant_disease_llama_inference


app = FastAPI()

UPLOAD_DIR = "static/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")

cnn_model = load_model("plant_disease_densenet.h5", compile=False)
yolo_model = YOLO("runs/detect/train/weights/best.pt")

classes = ["normal", "powdery", "rust"]


@app.get("/", response_class=HTMLResponse)
async def home():
    with open("farm.html", "r", encoding="utf-8") as f:
        return f.read()


def preprocess(img):
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, 0)
    return img


def cnn_predict(path):
    img = cv2.imread(path)
    img = preprocess(img)

    pred = cnn_model.predict(img)
    idx = np.argmax(pred)

    return classes[idx]


def yolo_detect(path):

    img = cv2.imread(path)

    results = yolo_model.predict(path, conf=0.15)

    color_map = {
        "rust": (0,0,255),
        "powdery": (255,0,0)
    }

    for r in results:

        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy()

        for box, conf, cls in zip(boxes, confs, classes):

            x1, y1, x2, y2 = map(int, box)

            label = yolo_model.names[int(cls)]

            color = color_map.get(label,(0,255,0))

            text = f"{label} {conf:.2f}"

            cv2.rectangle(img,(x1,y1),(x2,y2),color,6)

            (w,h),_ = cv2.getTextSize(
                text,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                2
            )

            cv2.rectangle(img,(x1,y1-h-10),(x1+w,y1),color,-1)

            cv2.putText(
                img,
                text,
                (x1,y1-5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0,0,0),
                2
            )

    bbox_name = f"bbox_{uuid.uuid4()}.jpg"
    bbox_path = os.path.join(UPLOAD_DIR, bbox_name)

    cv2.imwrite(bbox_path, img)

    return bbox_path


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):

    unique_name = str(uuid.uuid4())
    path = os.path.join(UPLOAD_DIR, f"upload_{unique_name}.jpg")

    with open(path, "wb") as f:
        f.write(await file.read())

    disease = cnn_predict(path)

    if disease == "normal":

        return JSONResponse({
            "bbox": None,
            "threat": "The plant is completely healthy",
            "problems": "",
            "solution": ""
        })

    if disease == "powdery":

        problems, solutions = plant_disease_llama_inference(path)

        return JSONResponse({
            "bbox": "/" + path.replace('\\','/'),
            "threat": "Powdery",
            "problems": problems,
            "solution": solutions
        })

    if disease == "rust":

        bbox = yolo_detect(path)

        problems, solutions = plant_disease_llama_inference(path)

        return JSONResponse({
            "bbox": "/" + bbox.replace('\\','/'),
            "threat": "",
            "problems": problems,
            "solution": solutions
        })