# attendance.py
import cv2
import os
import json
import csv
from datetime import datetime

trainer_file = os.path.join("trainer", "trainer.yml")
labels_file = os.path.join("trainer", "labels.json")
attendance_file = "attendance.csv"

if not os.path.exists(trainer_file) or not os.path.exists(labels_file):
    print("Trainer or labels not found. Run train_model.py first.")
    exit()

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(trainer_file)

with open(labels_file, "r") as f:
    label_map = json.load(f)
id2name = {int(v):k for k,v in label_map.items()}

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

if not os.path.exists(attendance_file) or os.path.getsize(attendance_file) == 0:
    with open(attendance_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "date", "time"])

def mark_attendance(name):
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    entries = []
    with open(attendance_file, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Skip empty rows or rows without required keys
            if row and "name" in row and "date" in row:
                entries.append(row)

    for row in entries:
        if row["name"] == name and row["date"] == date_str:
            return False

    with open(attendance_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([name, date_str, time_str])
    return True

cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("Cannot open camera")
    exit()

print("Starting attendance. Press 'q' to quit.")
while True:
    ret, frame = cam.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x,y,w,h) in faces:
        face_roi = gray[y:y+h, x:x+w]
        try:
            id_, conf = recognizer.predict(face_roi)
        except:
            continue
        if conf < 60:
            name = id2name.get(id_, "Unknown")
            already = mark_attendance(name)
            label = f"{name}" if already else f"{name} - already marked"
            color = (0,255,0) if already else (0,255,255)
        else:
            label = "Unknown"
            color = (0,0,255)

        cv2.rectangle(frame, (x,y), (x+w, y+h), color, 2)
        cv2.putText(frame, label, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Attendance", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
print("Exited.")
