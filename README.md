# Smart Access Control System
**CSCI435 — Computer Vision**  

A deployable Streamlit web application that implements smart access control using **integrated computer vision techniques**, a two-factor authentication terminal, anti-spoofing liveness detection, a threat blacklist, and a role-based access decision engine.



## Vision Capabilities

| No. | Capability | Implementation |
|---|---|---|
| 1 | Image enhancement | CLAHE on CIE-LAB luminance channel |
| 2 | Edge detection | Canny  |
| 3 | Keypoint detection | dlib 68-point facial landmark |
| 4 | Object detection | YOLOv8n-seg (COCO-pretrained) person detection  |
| 5 | Image segmentation | YOLOv8n-seg instance masks for each person |
| 6 | Object recognition | dlib ResNet-34 128-d face embedding + Euclidean distance matching |
| 7 | Face detection / recognition | HOG+SVM detector + ResNet identity matching |
| 8 | Video processing | Frame-by-frame webcam loop |
| 9 | Change detection & background modelling | MOG2 Gaussian Mixture Model foreground/background separation |
| 10 | Object tracking | YOLOv8n-seg person detection to detect tailgating |
| 11 | Binary morphological operations | closing then dilation on MOG2 foreground mask |

---

## Requirements

- **Python 3.10 – 3.13**
- A webcam 
- 2 GB free disk space
- Internet connection 
- Windows, macOS, or Linux



## Installation

### Step 1 — Clone the repository

```bash
git clone https://github.com/SaadiyahCodes/smart_access_control.git
cd smart_access_control
```

### Step 2 — Create a virtual environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Windows — dlib build failure?**  
> If `face-recognition` fails to install, first run:
> ```bash
> pip install cmake
> pip install dlib
> ```
> If that still fails, install [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with the **Desktop development with C++** workload selected, then retry.

> **Conda alternative :**
> ```bash
> conda create -n access_control python=3.10
> conda activate access_control
> conda install -c conda-forge dlib
> pip install -r requirements.txt
> ```



## Running the App

```bash
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`.



## Pages and Usage

### Home
Overview of the full vision pipeline, all roles, and quick-start guide.

### Security Terminal *(two-factor authentication)*
1. Enter your **username** and **password** - credentials are verified against the Users Table first.
2. If valid, the webcam opens and waits for a **stable face**.
3. **Blink once** to confirm liveness.
4. A **scanning animation** plays while the system does backend checks.
5. **Tailgating check** - YOLOv8n runs once; if more than one person is detected, access is denied immediately.
6. **Anti-spoofing** - static texture (LBP) + sharpness (Laplacian) + temporal motion check + DCT replay artifact check, which gives liveness result.
7. **Blacklist check**- if the face matches a blacklist entry (distance ≤ 0.50), an ALERT is issued and the process exits.
8. **1-vs-1 face verification** against the claimed username's stored encoding.
9. Result: **ACCESS GRANTED** or **SECURITY ALERT / ACCESS DENIED**. All outcomes are logged to the Access Log.

> **Camera quality toggle:** ON = normal anti-spoofing thresholds. OFF = relaxed thresholds with a warning banner (use for low-resolution or poor-lighting cameras).

### Register User

| Tab | Purpose |
|---|---|
| **Enroll via Live Camera** | Create an `admin` or `authorized` account with username, password (min 8 chars, upper+lower+special), and role. The webcam guides the user through a five-pose sequence (straight → left → right → up → down). Accepted frames are saved to `known_faces/` and their encodings averaged into a single 128-d vector written to the Users Table. |
| **Blacklist Entry** | Add a threat individual by name, threat reason, and face photos. Encoding is stored in the Blacklist Table and checked first in every pipeline run. |

After enrolment the KNN classifier is automatically retrained on all enrolled face images.

### Identify: Image
Upload a JPG/PNG and run the full pipeline in one click:
- CLAHE -> MOG2 -> HOG detection -> ResNet matching -> anti-spoofing -> RBAC decision -> YOLOv8n-seg tailgating

### Live Camera
Real-time webcam feed with full CV pipeline.

### Admin Panel
- View system stats (total users, ALLOW/DENY/ALERT counts)
- Retrain the KNN classifier manually
- Change user roles or remove users
- View and remove blacklist entries
- Change user passwords

### Access Log
Filterable table of every access event with timestamp, name, role, confidence, action, tailgating status, and source (image / terminal).


## Models Used

| Model | Type | Source | Purpose |
|---|---|---|---|
| dlib HOG+SVM | Pre-trained | `face_recognition_models` | Face bounding box detection |
| dlib ResNet-34 | Pre-trained | `face_recognition_models` | 128-d face embedding |
| dlib shape predictor | Pre-trained | `face_recognition_models` | 68 facial landmark keypoints |
| KNN Classifier | **Trained on custom data** | scikit-learn, trained at runtime | Secondary identity verification |
| YOLOv8n-seg | Pre-trained (COCO) | Ultralytics | Person detection for tailgating |
| MOG2 | Statistical model | OpenCV | Background subtraction and motion detection |

The **KNN classifier** is the project's custom-trained model: fitted from scratch on Canny+LBP+HOG feature vectors extracted from each enrolled user's face images, and retrained automatically on every new enrolment.

---

## Dependencies

| Library | Version | Purpose |
|---|---|---|
| `streamlit` | ≥1.32 | Web interface and camera fragment |
| `opencv-python` | ≥4.9 | CLAHE, MOG2, morphology, Canny, drawing |
| `face-recognition` | ≥1.3 | dlib HOG detector + ResNet embeddings |
| `numpy` | ≥1.24 | Array operations |
| `scikit-learn` | ≥1.4 | KNN classifier |
| `scikit-image` | ≥0.21 | LBP texture descriptor, HOG visualisation |
| `ultralytics` | ≥8.1 | YOLOv8n-seg detection + segmentation |
| `Pillow` | ≥10.2 | Image decode for uploads |
| `pandas` | ≥2.1 | Access log display |