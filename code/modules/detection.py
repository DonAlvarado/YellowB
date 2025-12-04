import cv2
import mediapipe as mp
import imutils
import os

from modules.gestures import GestureAnalyzer
from modules.overlay import overlay_image


mp_faceM = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils


class Detection:

    def __init__(self):

        # === Face Mesh ===
        self.face_mesh = mp_faceM.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # === Gesture Analyzer (nuevo por rangos) ===
        self.gesture_analyzer = GestureAnalyzer(ema_alpha=0.45)

        # === Load emojis ===
        self.happy_img = self.load_image("feliz.jpg")
        self.sad_img = self.load_image("triste.jpg")
        self.neutral_img = self.load_image("serio.jpg")
        self.surprised_img = self.load_image("sorprendido.jpg")
        self.thinking_img = self.load_image("duda.jpg")
        self.angry_img = self.load_image("enojado.jpg")
        self.freaky_img = self.load_image("freaky.jpg")
        self.wink_img = self.load_image("wink.jpg")

        self.size = (120, 120)

        # resize seguro
        self.happy_img = self.safe_resize(self.happy_img)
        self.sad_img = self.safe_resize(self.sad_img)
        self.neutral_img = self.safe_resize(self.neutral_img)
        self.surprised_img = self.safe_resize(self.surprised_img)
        self.thinking_img = self.safe_resize(self.thinking_img)
        self.angry_img = self.safe_resize(self.angry_img)
        self.freaky_img = self.safe_resize(self.freaky_img)
        self.wink_img = self.safe_resize(self.wink_img)

        # mapping de expresiones -> imagen
        self.emoji_map = {
            "smile": self.happy_img,
            "surprised": self.surprised_img,
            "thinking": self.thinking_img,
            "angry": self.angry_img,
            "wink": self.wink_img,
            "blink": self.sad_img,
            "mouth_open": self.surprised_img,
            "tongue_out": self.freaky_img,
            "neutral": self.neutral_img
        }

        self.is_calibrated = False


    # =============================
    # Load image safely
    # =============================
    def load_image(self, filename):
        base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "images"))
        full_path = os.path.join(base_path, filename)

        img = cv2.imread(full_path, cv2.IMREAD_UNCHANGED)

        if img is None:
            print(f"⚠️ Imagen NO encontrada: {full_path}")
        else:
            print(f"✅ Imagen cargada: {filename}")

        return img


    def safe_resize(self, img):
        if img is None:
            return None
        return cv2.resize(img, self.size)


    # =============================
    # MAIN DETECTION PIPELINE
    # =============================
    def detect(self, frame):

        frame = imutils.resize(frame, width=640)
        frame = cv2.flip(frame, 1)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(frame_rgb)

        label = "neutral"
        details = None

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:

                landmarks = face_landmarks.landmark

                # Calibración automática inicial
                if not self.is_calibrated:
                    self.gesture_analyzer.calibrate(landmarks)
                    self.is_calibrated = True
                    print("✅ Calibración inicial completada")

                # === ANÁLISIS REAL ===
                label, details = self.gesture_analyzer.analyze(landmarks)

                # === Dibujar malla facial ===
                mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=mp_faceM.FACEMESH_TESSELATION
                )

        # === Selección de emoji por label ===
        emoji = self.emoji_map.get(label, self.neutral_img)

        if emoji is not None:
            h, w, _ = frame.shape
            frame = overlay_image(frame, emoji, w - 130, h - 130)

        # === Texto principal ===
        cv2.putText(
            frame, label.upper(), (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1,
            (0, 255, 0), 2
        )

        # === DEBUG opcional en pantalla ===
        if details:
            y = 70
            for k, v in details["expr_scores"].items():
                text = f"{k}: {round(v, 2)}"
                cv2.putText(frame, text, (20, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 0), 1)
                y += 18

        return frame
