import math
from collections import defaultdict

# Landmark groups (MediaPipe face_mesh indexes)
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [263, 387, 385, 362, 380, 373]

MOUTH_TOP = 13
MOUTH_BOTTOM = 14
MOUTH_LEFT = 61
MOUTH_RIGHT = 291

LEFT_BROW_IN = 70
RIGHT_BROW_IN = 300
LEFT_EYE_TOP = 159
RIGHT_EYE_TOP = 386

class GestureAnalyzer:
    def __init__(self, ema_alpha=0.5):
        # EMA smoothing factor (0..1). Más alto = responde más rápido, menos suavizado.
        self.alpha = ema_alpha

        # EMA storage for metrics and expression scores
        self.ema = defaultdict(float)
        self.expr_ema = defaultdict(float)

        # Neutral calibration defaults (can call calibrate)
        self.neutral = {
            "interocular": None
        }

        # expression list / order of priority for tie-break
        self.expressions = [
            "wink", "blink", "mouth_open", "tongue_out",
            "smile", "surprised", "angry", "thinking", "neutral"
        ]

    # ===== util =====
    def _dist(self, p1, p2):
        return math.hypot(p1.x - p2.x, p1.y - p2.y)

    def _eye_ear(self, lm, eye_idx):
        # A, B, C as in typical EAR
        A = self._dist(lm[eye_idx[1]], lm[eye_idx[5]])
        B = self._dist(lm[eye_idx[2]], lm[eye_idx[4]])
        C = self._dist(lm[eye_idx[0]], lm[eye_idx[3]])
        if C == 0:
            return 0.0
        return (A + B) / (2.0 * C)

    def _lin_score(self, v, vmin, vmax):
        # map linear v in [vmin, vmax] -> [0,1], clamp
        if vmax == vmin:
            return 0.0
        s = (v - vmin) / (vmax - vmin)
        return max(0.0, min(1.0, s))

    def calibrate(self, landmarks):
        """Call once while in neutral pose to set base interocular scaling (optional)."""
        interocular = self._dist(landmarks[33], landmarks[263])
        self.neutral["interocular"] = interocular

    # ===== main API =====
    def analyze(self, lm):
        """
        lm: list of mediapipe landmarks (face_landmarks.landmark)
        returns: (label, scores_dict)
        """
        # --- compute base scale (interocular) ---
        interocular = self._dist(lm[33], lm[263])
        scale = interocular if interocular > 0 else (self.neutral.get("interocular") or 1.0)

        # --- EARs (eyes) ---
        left_ear = self._eye_ear(lm, LEFT_EYE_IDX) / (scale) * 1.0   # normalized by scale
        right_ear = self._eye_ear(lm, RIGHT_EYE_IDX) / (scale) * 1.0
        avg_ear = (left_ear + right_ear) / 2.0

        # --- mouth geometry ---
        mouth_open = self._dist(lm[MOUTH_TOP], lm[MOUTH_BOTTOM]) / scale
        mouth_width = self._dist(lm[MOUTH_LEFT], lm[MOUTH_RIGHT]) / scale

        # --- brow / eye-top distances (vertical) ---
        brow_left = self._dist(lm[LEFT_BROW_IN], lm[LEFT_EYE_TOP]) / scale
        brow_right = self._dist(lm[RIGHT_BROW_IN], lm[RIGHT_EYE_TOP]) / scale
        brow_avg = (brow_left + brow_right) / 2.0

        # --- brow inner separation (furrow) ---
        brow_inner_sep = self._dist(lm[LEFT_BROW_IN], lm[RIGHT_BROW_IN]) / scale

        # --- Derived metrics ---
        smile_ratio = mouth_width  # already normalized by interocular -> higher = wider mouth
        mouth_open_ratio = mouth_open / (mouth_width + 1e-6)  # how tall relative to width

        # --- Convert raw metrics to interpretable scores (0..1) using sensible ranges ---
        # Ranges chosen empirically; adjust below if needed.
        scores = {}
        # Eye openness: 0 closed, 1 very open
        scores["eye_open"] = self._lin_score(avg_ear, 0.003, 0.028)    # tune per cam
        # Mouth open absolute
        scores["mouth_open"] = self._lin_score(mouth_open, 0.01, 0.09)
        # Mouth wide (smile)
        scores["mouth_wide"] = self._lin_score(smile_ratio, 0.10, 0.28)
        # Smile = mouth wide but not tall
        scores["smile"] = max(0.0, scores["mouth_wide"] * (1.0 - scores["mouth_open"]))
        # Tongue/out: tall mouth_open combined with wide width
        scores["tongue"] = max(0.0, self._lin_score(mouth_open_ratio, 0.2, 1.2) * scores["mouth_wide"])
        # Surprise: mouth open AND eyes wide
        scores["surprised"] = min(scores["mouth_open"], scores["eye_open"])
        # Blink: eyes very low
        scores["blink"] = 1.0 - self._lin_score(avg_ear, 0.006, 0.02)
        # Wink: asymmetric eyes (one closed, other open)
        eye_diff = abs(left_ear - right_ear)
        scores["wink"] = self._lin_score(eye_diff, 0.0015, 0.03) * max(0.0, (1.0 - scores["eye_open"]))
        # Angry: brows closer together and lower (small brow_inner_sep, small brow_avg)
        brow_sep_score = 1.0 - self._lin_score(brow_inner_sep, 0.06, 0.12)  # small -> 1
        brow_low_score = 1.0 - self._lin_score(brow_avg, 0.02, 0.05)  # low -> 1
        scores["angry"] = max(0.0, brow_sep_score * brow_low_score)
        # Thinking / eyebrow raise: brows far from eyes (high brow_avg)
        scores["thinking"] = self._lin_score(brow_avg, 0.03, 0.07)

        # --- EMA smoothing per score to avoid jitter ---
        for k, v in scores.items():
            prev = self.ema.get(k, v)
            new = prev * (1 - self.alpha) + v * self.alpha
            self.ema[k] = new
            scores[k] = new

        # --- Combine scores into expression scores (weighted) ---
        expr_scores = {}
        expr_scores["wink"] = scores["wink"]
        expr_scores["blink"] = scores["blink"]
        expr_scores["mouth_open"] = scores["mouth_open"]
        expr_scores["tongue_out"] = scores["tongue"]
        expr_scores["smile"] = scores["smile"]
        expr_scores["surprised"] = scores["surprised"]
        expr_scores["angry"] = scores["angry"]
        expr_scores["thinking"] = scores["thinking"]
        expr_scores["neutral"] = 1.0 - max(scores.values())  # fallback

        # --- EMA smoothing for expression scores ---
        for k, v in expr_scores.items():
            prev = self.expr_ema.get(k, v)
            new = prev * (1 - self.alpha) + v * self.alpha
            self.expr_ema[k] = new
            expr_scores[k] = new

        # --- Decide label: choose highest expr score, but enforce hysteresis threshold ---
        label = max(expr_scores.items(), key=lambda x: x[1])[0]
        # require winner > threshold to avoid noise flipping; else neutral
        if expr_scores[label] < 0.35:
            label = "neutral"

        # If two are close, use priority order (wink, blink, mouth_open, tongue_out, smile, surprised, angry, thinking)
        # (This helps resolve ties where surprise & mouth_open both high)
        sorted_expr = sorted(expr_scores.items(), key=lambda x: x[1], reverse=True)
        top, top_score = sorted_expr[0]
        second_score = sorted_expr[1][1] if len(sorted_expr) > 1 else 0
        # if top is not sufficiently above second, use priority list
        if top_score - second_score < 0.12:
            for e in self.expressions:
                if expr_scores.get(e, 0) >= 0.28:
                    label = e
                    break

        # return label and raw/processed scores for debugging
        details = {
            "metrics": {
                "left_ear": left_ear,
                "right_ear": right_ear,
                "avg_ear": avg_ear,
                "mouth_open": mouth_open,
                "mouth_width": mouth_width,
                "mouth_open_ratio": mouth_open_ratio,
                "brow_avg": brow_avg,
                "brow_sep": brow_inner_sep
            },
            "scores": scores,
            "expr_scores": expr_scores
        }

        return label, details
