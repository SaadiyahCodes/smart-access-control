"""
Anti-Spoofing Module
"""

import numpy as np
import cv2
from skimage.feature import local_binary_pattern


EAR_BLINK_THRESHOLD  = 0.25    # EAR below this → blink
BLINKS_REQUIRED      = 1       # blinks needed to pass liveness in live mode
LBP_VARIANCE_THRESH  = 0.0015  # LBP histogram variance below this → suspicious
LAPLACIAN_THRESH     = 60.0    # Laplacian variance below this → too flat


#EAR
def _eye_aspect_ratio(eye_pts: list) -> float:
    """Compute EAR for one eye given its 6 landmark points as (x, y) tuples."""
    pts = np.array(eye_pts, dtype=np.float32)
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])
    return float((A + B) / (2.0 * C + 1e-6))


def compute_ear(landmarks: dict) -> tuple[float, bool]:
    if "left_eye" not in landmarks or "right_eye" not in landmarks:
        return 1.0, False
    l = _eye_aspect_ratio(landmarks["left_eye"])
    r = _eye_aspect_ratio(landmarks["right_eye"])
    avg = (l + r) / 2.0
    return avg, avg < EAR_BLINK_THRESHOLD


class BlinkTracker:

    def __init__(self):
        self.blink_count   = 0
        self._was_blinking = False
        self.last_ear      = 1.0

    def update(self, landmarks: dict) -> tuple[float, bool]:
        ear, blinking = compute_ear(landmarks)
        self.last_ear = ear
        # Rising edge: was blinking last frame, not blinking this frame → completed blink
        if self._was_blinking and not blinking:
            self.blink_count += 1
        self._was_blinking = blinking
        return ear, blinking

    @property
    def passed(self) -> bool:
        return self.blink_count >= BLINKS_REQUIRED

    def reset(self):
        self.blink_count   = 0
        self._was_blinking = False


#Texture check

def check_texture(gray_chip: np.ndarray) -> tuple[float, bool]:
    """
    LBP histogram variance as a real/printed face discriminator.
    Returns (variance, is_likely_real).
    """
    lbp  = local_binary_pattern(gray_chip, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=10, density=True)
    var  = float(np.var(hist))
    return var, var > LBP_VARIANCE_THRESH


#Laplacian sharpness

def check_sharpness(gray_chip: np.ndarray) -> tuple[float, bool]:

    lap   = cv2.Laplacian(gray_chip, cv2.CV_64F)
    score = float(lap.var())
    return score, score > LAPLACIAN_THRESH


#Combined static check

def static_spoof_check(gray_chip: np.ndarray, landmarks: dict = None) -> dict:

    tex_var,  tex_ok  = check_texture(gray_chip)
    lap_score, lap_ok = check_sharpness(gray_chip)

    ear = None
    if landmarks:
        ear, _ = compute_ear(landmarks)

    is_live = tex_ok and lap_ok

    return {
        "texture_variance": round(tex_var,  6),
        "texture_ok":       tex_ok,
        "laplacian_score":  round(lap_score, 2),
        "laplacian_ok":     lap_ok,
        "ear":              round(ear, 3) if ear is not None else None,
        "is_live":          is_live,
    }


# Temporal motion check

def temporal_spoof_check(
    prev_gray: "np.ndarray | None",
    curr_gray: np.ndarray,
    cache: dict,
    security_mode: str = "normal",
) -> dict:

    result = {"motion_score": 0.0, "motion_ok": True, "suspicious_static": False}

    if prev_gray is None or prev_gray.shape != curr_gray.shape:
        cache["prev_gray_face"] = curr_gray.copy()
        return result

    diff = cv2.absdiff(prev_gray, curr_gray)
    motion_score = float(np.mean(diff))
    result["motion_score"] = round(motion_score, 3)

    # Below this level the face is suspiciously static (printed / paused replay)
    static_thresh = {"normal": 1.0, "relaxed": 0.5}.get(security_mode, 1.0)
    result["suspicious_static"] = motion_score < static_thresh
    result["motion_ok"] = not result["suspicious_static"]

    cache["prev_gray_face"] = curr_gray.copy()
    return result


#Replay / screen artifact heuristic 

def replay_artifact_check(gray_face: np.ndarray) -> dict:
    f32 = np.float32(gray_face)
    dct = cv2.dct(f32)
    h, w = dct.shape

    total_energy = float(np.sum(np.abs(dct))) + 1e-6
    low_energy   = float(np.sum(np.abs(dct[:h // 4, :w // 4])))
    high_energy  = float(np.sum(np.abs(dct[h // 4:, w // 4:])))

    freq_ratio = high_energy / (low_energy + 1e-6)
    low_ratio  = low_energy / total_energy

    #Natural face: moderate freq_ratio, flat/screen dominated by low-freq DC
    freq_ok = 0.02 < freq_ratio < 20.0 and low_ratio < 0.97

    return {
        "freq_ratio": round(freq_ratio, 3),
        "low_ratio":  round(low_ratio,  3),
        "freq_ok":    freq_ok,
    }


#Spoof score aggregation

def aggregate_spoof_result(
    static_result:   dict,
    blink_passed:    bool,
    temporal_result: "dict | None" = None,
    replay_result:   "dict | None" = None,
    security_mode:   str = "normal",
) -> dict:

    tex_ok      = static_result.get("texture_ok",   True)
    lap_ok      = static_result.get("laplacian_ok", True)
    susp_static = (temporal_result or {}).get("suspicious_static", False)
    motion_ok   = (temporal_result or {}).get("motion_ok",   True)
    freq_ok     = (replay_result   or {}).get("freq_ok",     True)

    if security_mode == "relaxed":
        is_live = blink_passed
        if susp_static and not motion_ok:   #even relaxed catches completely static frames
            is_live = False
    else:  #normal
        is_live = blink_passed and tex_ok and lap_ok
        if is_live and susp_static:         #temporal check downgrades suspicious statics
            is_live = False

    if is_live:
        status = "LIVE"
    elif not blink_passed:
        status = "WAITING FOR BLINK"
    else:
        status = "SPOOF SUSPECTED"

    return {
        "is_live":           is_live,
        "status":            status,
        "texture_ok":        tex_ok,
        "laplacian_ok":      lap_ok,
        "motion_ok":         motion_ok,
        "freq_ok":           freq_ok,
        "blink_passed":      blink_passed,
        "suspicious_static": susp_static,
        "texture_variance":  static_result.get("texture_variance", 0.0),
        "laplacian_score":   static_result.get("laplacian_score",  0.0),
        "ear":               static_result.get("ear"),
    }
