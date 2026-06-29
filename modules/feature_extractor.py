"""
Feature Extractor

"""

import cv2
import numpy as np
import face_recognition
from skimage.feature import local_binary_pattern
from skimage.feature import hog as sk_hog

FACE_CHIP_SIZE = (64, 64)  
LBP_RADIUS     = 1
LBP_POINTS     = 8 


#Face alignment

def align_face(frame_bgr: np.ndarray, face_location: tuple):

    top, right, bottom, left = face_location
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    lm_list = face_recognition.face_landmarks(rgb, [face_location])
    landmarks = lm_list[0] if lm_list else {}

    aligned_frame = frame_bgr.copy()

    if "left_eye" in landmarks and "right_eye" in landmarks:
        l_eye = np.mean(landmarks["left_eye"],  axis=0)
        r_eye = np.mean(landmarks["right_eye"], axis=0)

        # Angle between eye centres
        angle = np.degrees(np.arctan2(r_eye[1] - l_eye[1], r_eye[0] - l_eye[0]))

        mid = ((l_eye + r_eye) / 2).astype(int)
        h, w = frame_bgr.shape[:2]
        M = cv2.getRotationMatrix2D((int(mid[0]), int(mid[1])), angle, 1.0)
        aligned_frame = cv2.warpAffine(frame_bgr, M, (w, h), flags=cv2.INTER_LINEAR)

    # Crop and normalise face chip
    face_roi = aligned_frame[top:bottom, left:right]
    if face_roi.size == 0:
        return aligned_frame, None, landmarks

    gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    # Histogram equalisation before descriptors for lighting robustness
    gray = cv2.equalizeHist(gray)
    gray_chip = cv2.resize(gray, FACE_CHIP_SIZE, interpolation=cv2.INTER_AREA)

    return aligned_frame, gray_chip, landmarks


#Classical descriptors

def extract_canny(gray_chip: np.ndarray):

    blurred  = cv2.GaussianBlur(gray_chip, (3, 3), sigmaX=0)
    edge_map = cv2.Canny(blurred, threshold1=30, threshold2=80)
    feat_vec = edge_map.flatten().astype(np.float32) / 255.0
    return edge_map, feat_vec


def extract_lbp(gray_chip: np.ndarray):

    lbp_img  = local_binary_pattern(gray_chip, P=LBP_POINTS, R=LBP_RADIUS, method="uniform")
    n_bins   = LBP_POINTS + 2
    hist, _  = np.histogram(lbp_img.ravel(), bins=n_bins, range=(0, n_bins))
    hist_f   = hist.astype(np.float32)
    hist_f  /= hist_f.sum() + 1e-7
    return lbp_img.astype(np.float32), hist_f


def extract_hog(gray_chip: np.ndarray):

    hog_vec, hog_img = sk_hog(
        gray_chip,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=True,
        feature_vector=True,
    )
    # Normalise visualisation to uint8
    hog_vis = cv2.normalize(hog_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return hog_vis, hog_vec.astype(np.float32)


#Full pipeline
def extract_all(frame_bgr: np.ndarray, face_location: tuple) -> dict | None:

    aligned_frame, gray_chip, landmarks = align_face(frame_bgr, face_location)
    if gray_chip is None:
        return None

    canny_map, canny_vec = extract_canny(gray_chip)
    lbp_image, lbp_vec   = extract_lbp(gray_chip)
    hog_vis,   hog_vec   = extract_hog(gray_chip)

    feature_vector = np.concatenate([canny_vec, lbp_vec, hog_vec])

    return {
        "aligned_frame":  aligned_frame,
        "gray_chip":      gray_chip,
        "canny_map":      canny_map,
        "lbp_image":      lbp_image,
        "hog_vis":        hog_vis,
        "feature_vector": feature_vector,
        "landmarks":      landmarks,
    }
