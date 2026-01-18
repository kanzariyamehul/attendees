# capture_images.py
import cv2
import os

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def capture_person_images(person_name, samples=40):
    save_dir = os.path.join("dataset", person_name)
    ensure_dir(save_dir)

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Cannot open camera")
        return

    print("Press 's' to save frame, 'q' to quit.")
    count = 0
    while True:
        ret, frame = cam.read()
        if not ret:
            print("Failed to grab frame")
            break

        cv2.imshow("Frame - press s to save", frame)
        k = cv2.waitKey(1) & 0xFF

        if k == ord('s'):
            count += 1
            filename = os.path.join(save_dir, f"{person_name}_{count}.jpg")
            cv2.imwrite(filename, frame)
            print(f"Saved {filename} ({count}/{samples})")
            if count >= samples:
                print("Collected required samples.")
                break
        elif k == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    name = input("Enter person name (no spaces): ").strip()
    capture_person_images(name)
