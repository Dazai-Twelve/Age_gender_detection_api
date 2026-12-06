# Age & Gender Detection API

Computer vision service for face detection, age estimation, and gender classification using **OpenCV DNN** and pre-trained **Caffe** / **TensorFlow** models, packaged with Docker.

## Models Included
- **Face Detection:** `opencv_face_detector.pbtxt` & `opencv_face_detector_uint8.pb`
- **Age Estimation:** `age_deploy.prototxt` & `age_net.caffemodel`
- **Gender Classification:** `gender_deploy.prototxt` & `gender_net.caffemodel`

## Run Locally
```bash
pip install -r requirements.txt
python main.py
```

## Run with Docker
```bash
docker build -t age-gender-api .
docker run -p 8000:8000 age-gender-api
```