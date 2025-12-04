import cv2

class Camera:

    def __init__(self, source=0):
        self.cam = cv2.VideoCapture(source)

    def get_frame(self):
        ret, frame = self.cam.read()
        if not ret:
            return None

        cv2.imshow("Camera", frame)
        return frame

    def release(self):
        self.cam.release()
        cv2.destroyAllWindows()
