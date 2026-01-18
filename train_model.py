# train_model.py
import cv2
import os
import numpy as np
import json

dataset_path = "dataset"
trainer_path = "trainer"

if not os.path.exists(trainer_path):
    os.makedirs(trainer_path)

face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
recognizer = cv2.face.LBPHFaceRecognizer_create()

def get_images_and_labels(path):
    image_paths = []
    for root, dirs, files in os.walk(path):
        for f in files:
            if f.lower().endswith(("png","jpg","jpeg")):
                image_paths.append(os.path.join(root, f))

    face_samples = []
    ids = []
    label_map = {}  # name -> id
    next_id = 0

    for image_path in image_paths:
        img = cv2.imread(image_path)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        person_name = os.path.basename(os.path.dirname(image_path))
        if person_name not in label_map:
            label_map[person_name] = next_id
            next_id += 1
        id_ = label_map[person_name]

        for (x,y,w,h) in faces:
            face_samples.append(gray[y:y+h, x:x+w])
            ids.append(id_)

    return face_samples, ids, label_map

if __name__ == "__main__":
    print("Gathering images and labels...")
    faces, ids, label_map = get_images_and_labels(dataset_path)
    if not faces:
        print("No faces found. Make sure dataset exists and contains face images.")
        exit()

    print("Training model...")
    recognizer.train(faces, np.array(ids))
    trainer_file = os.path.join(trainer_path, "trainer.yml")
    recognizer.save(trainer_file)
    with open(os.path.join(trainer_path, "labels.json"), "w") as f:
        json.dump(label_map, f)
    print(f"Training completed. Model saved to {trainer_file}")
    print(f"Label map saved to {os.path.join(trainer_path, 'labels.json')}")
