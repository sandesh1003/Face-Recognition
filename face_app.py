"""Face detection (Haar cascade or SCRFD) and recognition (ArcFace)."""
import argparse
import warnings
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis

warnings.filterwarnings("ignore", category=FutureWarning)
DB_FILE = Path("face_db.npz")
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_model():
    # SCRFD detector + ArcFace embedder; downloads on first run
    app = FaceAnalysis(name="buffalo_s", allowed_modules=["detection", "recognition"],
                       providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    return app


def read_image(path):
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"Cannot read image: {path}")
    return img


def register(app, folder):
    """folder/<person_name>/*.jpg -> one averaged ArcFace embedding per person."""
    names, embeddings = [], []
    for person in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
        vectors = []
        for file in sorted(person.iterdir()):
            if file.suffix.lower() not in IMAGE_TYPES:
                continue
            faces = app.get(read_image(file))
            if len(faces) != 1:
                print(f"Skipped {file}: found {len(faces)} faces, need exactly 1")
                continue
            vectors.append(faces[0].normed_embedding)
        if vectors:
            mean = np.mean(vectors, axis=0)
            names.append(person.name)
            embeddings.append(mean / np.linalg.norm(mean))
            print(f"Registered {person.name} from {len(vectors)} photo(s)")
    if not names:
        raise SystemExit("No faces registered.")
    np.savez(DB_FILE, names=np.array(names), embeddings=np.array(embeddings))


def load_db():
    if not DB_FILE.exists():
        print("No face database found: every face will be 'Unknown'.")
        return [], None
    data = np.load(DB_FILE)
    return list(data["names"]), data["embeddings"]


def identify(embedding, names, embeddings, threshold):
    if not names:
        return "Unknown", 0.0
    scores = embeddings @ embedding  # cosine similarity (unit vectors)
    best = int(np.argmax(scores))
    name = names[best] if scores[best] >= threshold else "Unknown"
    return str(name), float(scores[best])


def draw(frame, box, label, color):
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, label, (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def make_processor(args):
    """Return a function that annotates a frame and returns the face count."""
    if args.detector == "haar":  # classical detector, detection only
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

        def process(frame):
            gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            boxes = cascade.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
            for x, y, w, h in boxes:
                draw(frame, (x, y, x + w, y + h), "Face", (255, 180, 0))
            return len(boxes)
        return process

    app = load_model()
    names, embeddings = load_db()

    def process(frame):
        faces = app.get(frame)
        for face in faces:
            name, score = identify(face.normed_embedding, names, embeddings, args.threshold)
            color = (0, 0, 255) if name == "Unknown" else (0, 200, 0)
            draw(frame, face.bbox, f"{name} {score:.2f}" if names else name, color)
        return len(faces)
    return process


def run_video(process, source, output):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source: {source}")
    writer = None
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        process(frame)
        if output:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)
        if source.isdigit():  # live webcam preview
            cv2.imshow("Press q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    if writer:
        writer.release()
    if source.isdigit():
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["register", "image", "video"])
    parser.add_argument("source", help="people folder, image, video file, or 0 for webcam")
    parser.add_argument("-o", "--output", help="save the annotated result here")
    parser.add_argument("--detector", choices=["scrfd", "haar"], default="scrfd")
    parser.add_argument("--threshold", type=float, default=0.4)
    args = parser.parse_args()

    if args.mode == "register":
        register(load_model(), args.source)
        return
    process = make_processor(args)
    if args.mode == "image":
        frame = read_image(args.source)
        print(f"Faces detected: {process(frame)}")
        out = args.output or "result.jpg"
        if not cv2.imwrite(out, frame):
            raise SystemExit(f"Could not save {out}")
        print(f"Saved {out}")
    else:
        run_video(process, args.source, args.output)


if __name__ == "__main__":
    main()
