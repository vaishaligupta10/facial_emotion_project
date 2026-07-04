import cv2
import numpy as np
import os
import urllib.request
import ssl

# 1. Bypassing SSL restrictions safely
context = ssl._create_unverified_context()

# 2. Paths & Download URLs for models
onnx_model_url = "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
model_path = "emotion-ferplus.onnx"

face_xml_url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
face_xml_path = "haarcascade_frontalface_default.xml"

# Download Emotion ONNX Model if missing
if not os.path.exists(model_path):
    print("Downloading lightweight emotion model... Please wait.")
    with urllib.request.urlopen(onnx_model_url, context=context) as response, open(model_path, 'wb') as out_file:
        out_file.write(response.read())
    print("Emotion model download complete!")

# Download Face Cascade XML if missing
if not os.path.exists(face_xml_path):
    print("Downloading local face tracker file... Please wait.")
    with urllib.request.urlopen(face_xml_url, context=context) as response, open(face_xml_path, 'wb') as out_file:
        out_file.write(response.read())
    print("Face tracker download complete!")

# 3. Load Detectors explicitly from your local project folder
face_cascade = cv2.CascadeClassifier(face_xml_path)
net = cv2.dnn.readNetFromONNX(model_path)

emotion_labels = ['Neutral', 'Happy', 'Surprise', 'Sad', 'Angry', 'Disgust', 'Fear', 'Contempt']

# 4. Start Webcam Loop
cap = cv2.VideoCapture(0)

print("Starting video loop... Press 'q' on the camera window to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(60, 60))

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        # Preprocess face for the ONNX model (expects 64x64 grayscale)
        face_roi = gray[y:y+h, x:x+w]
        blob = cv2.dnn.blobFromImage(face_roi, 1.0, (64, 64), 0, swapRB=False, crop=False)

        net.setInput(blob)
        preds = net.forward()
        
        emotion_idx = np.argmax(preds[0])
        label = emotion_labels[emotion_idx]

        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow('Pure OpenCV Emotion Recognition', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()