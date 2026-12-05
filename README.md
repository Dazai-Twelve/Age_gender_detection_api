<h1 align="center">🧒 Age-Based Image Gateway</h1>

<p align="center">
  <b>A FastAPI service that looks at the faces in an image, estimates their ages, and decides where the image goes next.</b><br/>
  Images with a child in them are forwarded to a downstream screening model. Images of adults only are rejected.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/OpenCV-DNN-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/Docker-ready-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker" />
  <img src="https://img.shields.io/badge/Cloud_Run-downstream-4285F4?style=flat-square&logo=googlecloud&logoColor=white" alt="Cloud Run" />
</p>

---

## 🔁 Request flow

```mermaid
flowchart TD
    U[Client uploads image<br/>POST /process] --> V{Is it an image?}
    V -- no --> E400[400 Bad Request]
    V -- yes --> F[OpenCV DNN face detector<br/>confidence > 0.7]
    F -- no faces --> NF[200 · no_faces_detected]
    F -- faces --> A[Caffe age CNN per face<br/>8 age bands]
    A --> AN[Draw boxes + labels<br/>save annotated image]
    AN --> K{Any face ≤ 20?}
    K -- yes --> FW[Forward image to<br/>downstream screening API]
    FW --> OK[200 · processing_approved]
    K -- no --> R[403 · rejected_adult]
```

**Age bands:** `0-2` · `4-6` · `8-12` · `15-20` count as **kid**; `25-32` · `38-43` · `48-53` · `60-100` count as **adult**.

---

## 📡 API

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Health / welcome message |
| `POST` | `/process` | Multipart upload (`file`). Runs the age check and routes the image |
| `GET` | `/annotated_age/{file}` | Annotated image with face boxes and age labels |

Interactive docs are at **`/docs`** (Swagger UI) once the server is running.

<details>
<summary><b>Example: image contains a child</b> → <code>200</code></summary>

```json
{
  "status": "processing_approved",
  "message": "Image contains kids and was forwarded for further processing.",
  "age_check_summary": {
    "has_faces": true,
    "contains_kids": true,
    "total_faces": 2,
    "kids_count": 1,
    "adults_count": 1,
    "annotated_image_url": "/annotated_age/annotated_3f9c....jpg"
  },
  "downstream_api_result": { "...": "response from the screening model" }
}
```
</details>

<details>
<summary><b>Example: adults only</b> → <code>403</code></summary>

```json
{
  "status": "rejected_adult",
  "message": "Age is invalid. Image contains only adults and was not processed further.",
  "age_check_result": { "has_faces": true, "contains_kids": false, "total_faces": 1, "kids_count": 0, "adults_count": 1 }
}
```
</details>

```bash
curl -X POST http://localhost:8000/process -F "file=@family.jpg"
```

---

## 🚀 Getting started

### 1. Get the model weights

The `.pb` and `.caffemodel` weights are stored with Git LFS. If they did not come down with your clone, take them from the original
[Gender-and-Age-Detection](https://github.com/smahesh29/Gender-and-Age-Detection) project and put them in the repo root:

```
opencv_face_detector.pbtxt     opencv_face_detector_uint8.pb
age_deploy.prototxt            age_net.caffemodel
gender_deploy.prototxt         gender_net.caffemodel
```

### 2a. Run with Docker

```bash
docker build -t age-gateway .
docker run -p 8000:8000 age-gateway
```

### 2b. Run locally

```bash
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### Bonus: webcam / image demo with gender

`detect.py` is a standalone OpenCV script that labels **age and gender** live:

```bash
python detect.py                 # webcam
python detect.py --image kid.jpg # single image
```

---

## ⚙️ Configuration

| What | Where | Default |
|---|---|---|
| Downstream API URL | `forward_to_next_api()` in `main.py` | Cloud Run `/predict/` endpoint |
| Face confidence threshold | `highlightFace_and_annotate()` | `0.7` |
| Which bands count as kids | `is_kid()` | `0-2`, `4-6`, `8-12`, `15-20` |
| CORS origins | `CORSMiddleware` | `*` (lock this down in production) |

---

## 🗂️ Project structure

```
├── main.py                 # FastAPI gateway
├── detect.py               # Standalone age + gender demo (webcam / image)
├── Dockerfile
├── requirements.txt
├── *.prototxt / *.pbtxt    # Network definitions
└── *.caffemodel / *.pb     # Weights (Git LFS)
```

---

## 🙏 Credits

Face, age and gender models from the Levi & Hassner age/gender CNN, via
[smahesh29/Gender-and-Age-Detection](https://github.com/smahesh29/Gender-and-Age-Detection).

<p align="center">Built by <a href="https://github.com/Dazai-Twelve">Rudra Verma</a></p>
