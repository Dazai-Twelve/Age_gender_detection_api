# 🧒 Age_gender_detection_api — Age-Gated Image Gateway

![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV_DNN-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)

FastAPI computer-vision microservice (`v1.1.0`) acting as an **age-verification gateway**: it detects faces using **OpenCV ResNet-10 SSD**, estimates age brackets with **Caffe AgeNet**, rejects adult-only uploads (`HTTP 403`), and forwards child-containing images downstream to the **Autism Detection Cloud Run API**.

---

## 🔀 Request & Inference Decision Flow

```mermaid
flowchart TD
    REQ["POST /process (Multipart Image)"] --> VAL{"Valid image/* MIME?"}
    VAL -- No --> E400["HTTP 400 Bad Request"]
    VAL -- Yes --> FACE["OpenCV DNN Face Detector (conf > 0.7)"]
    FACE --> HAS{"Faces detected?"}
    HAS -- No --> NOFACE["200 OK: status = no_faces_detected"]
    HAS -- Yes --> AGE["Caffe AgeNet (227x227 crop) -> 8 Age Buckets"]
    AGE --> SAVE["Save Annotated Image -> /annotated_age/{uuid}.jpg"]
    SAVE --> KID{"Any face in (0-2), (4-6), (8-12), (15-20)?"}
    KID -- No --> ADULT["HTTP 403 Forbidden: status = rejected_adult"]
    KID -- Yes --> FWD["httpx POST -> Downstream /predict/ (Cloud Run)"]
    FWD --> OK["200 OK: status = processing_approved + downstream_api_result"]
```

---

## 🧠 Models & API Endpoints

| Asset / Endpoint | Purpose | Details |
| :--- | :--- | :--- |
| `opencv_face_detector_uint8.pb` + `.pbtxt` | Face bounding-box detection | 300×300 blob, confidence threshold `0.7`, `padding=20px` |
| `age_net.caffemodel` + `age_deploy.prototxt` | Age-group classification | 8 classes: `(0-2)`, `(4-6)`, `(8-12)`, `(15-20)`, `(25-32)`, `(38-43)`, `(48-53)`, `(60-100)` |
| `gender_net.caffemodel` + `detect.py` | Standalone Age + Gender CLI/Webcam | Supports `--image` or live webcam capture |
| `GET /` | Health / root check | Returns gateway welcome JSON |
| `POST /process` | Age-gated inference + forwarding | Returns summary, `/annotated_age/...` URL, and downstream prediction |
| `GET /annotated_age/{file}` | Static annotated output | Serves bounding-box + age-labeled JPEGs |

---

## 🚀 Run Locally & with Docker

```bash
# Local
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000

# Docker (Python 3.9-slim + OpenCV system libs)
docker build -t age-gateway-api .
docker run -p 8000:8000 age-gateway-api
```