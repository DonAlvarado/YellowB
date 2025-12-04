from modules.cam import Camera
from modules.detection import Detection
import cv2

camera = Camera(0)
detector = Detection()

while True:
    ret, frame = camera.cam.read()
    if not ret:
        break

    frame = detector.detect(frame)

    cv2.imshow("Detección", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

camera.release()
