# Face Detection and Recognition

## Objective
Detect faces in images, video and webcam feeds, and identify registered people.

## Method
1. **Detection:** SCRFD (deep learning), or OpenCV Haar cascade for comparison (detection only).
2. **Alignment:** InsightFace aligns each SCRFD face using five landmarks.
3. **Embedding:** a pre-trained ArcFace-loss model (MobileFaceNet, `buffalo_s`) gives a 512-value vector.
4. **Matching:** cosine similarity with each registered person; below the threshold (0.4) means "Unknown".

## Setup (use a fresh virtual environment)
    python -m venv venv
    source venv/bin/activate        # Windows: venv\Scripts\activate
    pip install -r requirements.txt

The first run downloads the models (internet needed).
For the webcam window, keep `opencv-python` (not the headless build).

## Usage
Put photos in `people/<name>/photo.jpg` (one face per photo, 3-5 photos each).

    python face_app.py register people
    python face_app.py image group.jpg -o result.jpg
    python face_app.py video clip.mp4 -o result.mp4
    python face_app.py video 0                      # webcam, q to quit
    python face_app.py image group.jpg --detector haar

## Test results (one sample group photo with 6 faces)
| Detector | Faces found | False detections |
|---|---|---|
| SCRFD | 6 of 6 | 0 |
| Haar cascade | 3 of 6 | 1 |

Recognition: three people registered from crops of this same photo were matched
(scores above 0.9) and the other three were marked Unknown. This only checks that
the pipeline works; it is **not** an accuracy measurement. To measure accuracy,
test on different photos of the registered people.

## Limitations and future work
- No liveness check, so a printed photo can fool it.
- Accuracy can drop with poor light, side views, blur or masks.
- Video is processed frame by frame; adding tracking would make it faster.

## Ethics and licence
Register people only with their consent; `face_db.npz` holds biometric data.
InsightFace pre-trained models are for non-commercial research use.
