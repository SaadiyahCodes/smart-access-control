"""
Live Camera Enrollment

"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import cv2
import numpy as np
import face_recognition as fr

from modules.anti_spoofing import static_spoof_check
from modules.database import create_user, update_face_encoding
from modules.knn_engine import train_knn

KNOWN_FACES_DIR = "database/known_faces"

#Pose sequence
# Each pose: (key, instruction shown to the user, validator name)
POSE_SEQUENCE = [
    ("straight", "Look straight at the camera"),
    ("left",     "Turn your head to the LEFT"),
    ("right",    "Turn your head to the RIGHT"),
    ("up",       "Tilt your head UP"),
    ("down",     "Tilt your head DOWN"),
]


SAMPLES_PER_POSE = 6

MIN_CAPTURE_GAP_FRAMES = 3

# Pose heuristic thresholds 
YAW_TURN_RATIO       = 0.18   # nose-tip x-offset from eye midpoint / inter_eye_dist
PITCH_UP_RATIO        = 0.12  # chin-to-eye-line vertical ratio decrease, "up"
PITCH_DOWN_RATIO      = 0.08  # chin-to-eye-line vertical ratio increase, "down"


@dataclass
class PoseProgress:
    key: str
    instruction: str
    collected: int = 0
    target: int = SAMPLES_PER_POSE
    done: bool = False


@dataclass
class EnrollmentSession:

    username: str
    name: str
    role: str

    poses: list[PoseProgress] = field(default_factory=lambda: [
        PoseProgress(key=k, instruction=instr) for k, instr in POSE_SEQUENCE
    ])
    current_pose_idx: int = 0
    encodings: list = field(default_factory=list)
    saved_image_paths: list = field(default_factory=list)  # mirrors `encodings` 1:1
    _frame_n: int = 0
    _last_capture_frame: int = -999
    _straight_baseline_chin_ratio: float | None = None
    _consecutive_no_face: int = 0

    #Public state
    @property
    def current_pose(self) -> PoseProgress | None:
        if self.current_pose_idx >= len(self.poses):
            return None
        return self.poses[self.current_pose_idx]

    @property
    def is_complete(self) -> bool:
        return self.current_pose_idx >= len(self.poses)

    @property
    def total_collected(self) -> int:
        return len(self.encodings)

    @property
    def total_target(self) -> int:
        return sum(p.target for p in self.poses)

    #Frame processing
    def process_frame(self, frame_bgr: np.ndarray) -> dict:

        self._frame_n += 1
        pose = self.current_pose

        if pose is None:
            return self._result("enrollment_complete", None,
                                "All poses captured — ready to finalise.")

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        locs = fr.face_locations(rgb, model="hog")
        if not locs:
            self._consecutive_no_face += 1

            if pose.key == "down" and self._consecutive_no_face <= 5 and self._frame_n > 1:
                return self._result(
                    "no_face", None,
                    "Lost the face, ease off the tilt.",
                    pose,
                )
            return self._result("no_face", None, "No face detected — center your face.", pose)

        self._consecutive_no_face = 0

        # Use the largest detected face (closest / most prominent)
        loc = max(locs, key=lambda l: (l[2] - l[0]) * (l[1] - l[3]))
        top, right, bottom, left = loc
        face_box = {"top": top, "right": right, "bottom": bottom, "left": left}

        # Respect a short cooldown so we don't grab near-identical consecutive frames
        if self._frame_n - self._last_capture_frame < MIN_CAPTURE_GAP_FRAMES:
            return self._result("cooldown", face_box, "Hold the pose…", pose)

        #Quality gate 1: anti-spoofing (texture + sharpness)
        lm_list = fr.face_landmarks(rgb, [loc])
        lm = lm_list[0] if lm_list else {}

        roi = frame_bgr[top:bottom, left:right]
        if roi.size == 0:
            return self._result("no_face", face_box, "Face crop invalid — reposition.", pose)
        gray = cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (64, 64))

        spoof = static_spoof_check(gray, lm)
        if not spoof.get("is_live", True):
            return self._result("spoof_rejected", face_box,
                                f"Liveness check failed ({spoof.get('status', 'SPOOF SUSPECTED')}). "
                                "Use a real camera feed, good lighting.", pose)
        if not spoof.get("laplacian_ok", True):
            return self._result("blurry", face_box,
                                "Image too blurry — hold still.", pose)

        #Quality gate 2: pose confirmation 
        matched, hint = self._pose_matches(pose.key, lm)
        if not matched:
            return self._result("pose_mismatch", face_box, hint or pose.instruction, pose)

        #Capture
        encs = fr.face_encodings(rgb, [loc])
        if not encs:
            return self._result("no_face", face_box, "Could not encode face — try again.", pose)

        self.encodings.append(encs[0])
        pose.collected += 1
        self._last_capture_frame = self._frame_n


        saved_path = self._save_sample_image(frame_bgr, face_box, pose.key, pose.collected)
        self.saved_image_paths.append(saved_path)

        if pose.collected >= pose.target:
            pose.done = True
            self.current_pose_idx += 1
            if self.current_pose_idx >= len(self.poses):
                return self._result("enrollment_complete", face_box,
                                    "All poses captured — ready to finalise.")
            next_pose = self.poses[self.current_pose_idx]
            return self._result("pose_complete", face_box,
                                f"'{pose.instruction}' done. Next: {next_pose.instruction}", pose)

        return self._result("captured", face_box,
                            f"Captured {pose.collected}/{pose.target} for '{pose.instruction}'.", pose)

    def _save_sample_image(self, frame_bgr: np.ndarray, face_box: dict,
                           pose_key: str, sample_n: int) -> str | None:

        try:
            user_dir = os.path.join(KNOWN_FACES_DIR, self.username)
            os.makedirs(user_dir, exist_ok=True)

            h, w = frame_bgr.shape[:2]
            margin = int(0.25 * max(face_box["bottom"] - face_box["top"],
                                    face_box["right"] - face_box["left"]))
            top    = max(face_box["top"] - margin, 0)
            bottom = min(face_box["bottom"] + margin, h)
            left   = max(face_box["left"] - margin, 0)
            right  = min(face_box["right"] + margin, w)
            crop = frame_bgr[top:bottom, left:right]
            if crop.size == 0:
                return None

            filename = f"{pose_key}_{sample_n:02d}.jpg"
            path = os.path.join(user_dir, filename)
            ok = cv2.imwrite(path, crop)
            return path if ok else None
        except Exception:
            return None

    #Pose heuristic 
    def _pose_matches(self, pose_key: str, landmarks: dict) -> tuple[bool, str | None]:

        chin = landmarks.get("chin")
        l_eye = landmarks.get("left_eye")
        r_eye = landmarks.get("right_eye")
        nose = landmarks.get("nose_tip")

        if pose_key == "straight":

            if chin and l_eye and r_eye:
                l_eye_c = np.mean(l_eye, axis=0)
                r_eye_c = np.mean(r_eye, axis=0)
                eye_mid = (l_eye_c + r_eye_c) / 2.0
                inter_eye = max(np.linalg.norm(r_eye_c - l_eye_c), 1e-5)
                chin_tip = max(chin, key=lambda p: p[1])
                self._straight_baseline_chin_ratio = (chin_tip[1] - eye_mid[1]) / inter_eye
            return True, None

        if not (l_eye and r_eye and nose):
            return False, None

        l_eye_c = np.mean(l_eye, axis=0)
        r_eye_c = np.mean(r_eye, axis=0)
        nose_c = np.mean(nose, axis=0)
        eye_mid = (l_eye_c + r_eye_c) / 2.0
        inter_eye = max(np.linalg.norm(r_eye_c - l_eye_c), 1e-5)

        if pose_key in ("left", "right"):
            yaw_ratio = (nose_c[0] - eye_mid[0]) / inter_eye
            if pose_key == "left":

                return yaw_ratio > YAW_TURN_RATIO, None
            return yaw_ratio < -YAW_TURN_RATIO, None

        #up / down: chin-line pitch signal
        if not chin:
            return False, None
        chin_tip = max(chin, key=lambda p: p[1])
        chin_ratio = (chin_tip[1] - eye_mid[1]) / inter_eye
        baseline = self._straight_baseline_chin_ratio or chin_ratio

        if pose_key == "up":
            # Tilting up brings the chin closer to the eye line (ratio drops)
            return (baseline - chin_ratio) > PITCH_UP_RATIO, None

        if pose_key == "down":
            # Tilting down pushes the chin further below the eye line
            delta = chin_ratio - baseline
            if delta > PITCH_DOWN_RATIO:
                return True, None
            return False, "Tilt your head down just a little more…"

        return False, None

    def _result(self, status: str, face_box, message: str, pose: PoseProgress | None = None) -> dict:
        return {
            "status": status,
            "face_box": face_box,
            "message": message,
            "pose": pose if pose is not None else self.current_pose,
            "total_collected": self.total_collected,
            "total_target": self.total_target,
        }

    #Finalisation
    def finalize(self, password: str | None = None) -> tuple[bool, str]:

        if not self.encodings:
            return False, "No valid face samples were collected."
        if len(self.encodings) < self.total_target:
            return False, (
                f"Only {len(self.encodings)}/{self.total_target} samples collected — "
                "finish all poses before finalising."
            )

        final_encoding = np.mean(np.stack(self.encodings, axis=0), axis=0)

        if password is not None:
            ok, msg = create_user(self.name, self.username, password, self.role, final_encoding)
        else:
            update_face_encoding(self.username, final_encoding)
            ok, msg = True, f"Face encoding updated for '{self.username}' from {len(self.encodings)} samples."

        if not ok:
            return ok, msg

        knn_ok, knn_msg = train_knn()
        if knn_ok:
            msg += f" KNN classifier retrained ({knn_msg})."
        else:
            msg += f" (Note: KNN retrain skipped — {knn_msg})"

        return True, msg

    def reset_current_pose(self) -> None:
        """Allow the UI to let the user redo the in-progress pose from scratch."""
        pose = self.current_pose
        if pose is None:
            return
        if pose.collected:

            self.encodings = self.encodings[: len(self.encodings) - pose.collected]
            stale_paths = self.saved_image_paths[len(self.saved_image_paths) - pose.collected:]
            for p in stale_paths:
                if p:
                    try:
                        os.remove(p)
                    except OSError:
                        pass
            self.saved_image_paths = self.saved_image_paths[: len(self.saved_image_paths) - pose.collected]
        pose.collected = 0
        pose.done = False