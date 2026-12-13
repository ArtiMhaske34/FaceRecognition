# FaceSecure

FaceSecure is a face recognition and attendance prototype by **Arti Mhaske & Team (2025)**. It uses InsightFace to match a face against enrolled identities and MediaPipe to look for blinks and movement across video frames.

The [webcam notebook](Interactive-1.ipynb) explores recognition in a live video loop. The [FastAPI application](app.py) accepts images over HTTP and records recognition attempts. They use different matching rules and liveness checks.

## Compare the two implementations

| Feature | Interactive notebook | FastAPI application |
| --- | --- | --- |
| Input | OpenCV webcam stream | One image or an ordered sequence of frames |
| Enrollment | Requests up to 200 samples per person, then averages and normalizes embeddings | Stores the first detected face from one registration image |
| Identity matching | Cosine similarity ≥ 0.55 | Euclidean distance ≤ 0.60 on normalized embeddings |
| Blink detection | Adaptive eye aspect ratio (EAR) threshold at 80% of baseline | Fixed EAR threshold of 0.20 |
| Liveness rule | Recent blink **or** smoothed face movement above 2 pixels | At least one blink **and** 10 pixels of cumulative nose movement on `/recognize_live` |
| Face Mesh | Up to 3 faces, sampled every fifth frame | One face per sequence |
| Runtime | Requests CUDA. Saved runs show CPU execution | ONNX Runtime CPU provider |
| Output | Webcam overlay with identity and liveness | JSON results, attendance history and webcam stream |

**Use `POST /recognize_live` for liveness checks.** The single-image `/detect_face` route sets `isLive` to true whenever it detects a face. It cannot verify a blink from one image.

## How recognition works

1. **Enroll.** InsightFace extracts a 512-dimensional ArcFace embedding. The application saves the normalized vector under the person's name.
2. **Match.** The API compares a query vector with the enrolled vectors and returns the nearest identity if it falls within the distance threshold. Otherwise it returns `Unknown`.
3. **Check liveness.** For a sequence, MediaPipe Face Mesh tracks eyelid separation and nose position. The API counts a blink when the eyes reopen and sums the distance the nose travels between frames. For identity matching, it tries the middle frame first and falls back to another frame with a detectable face.
4. **Record the attempt.** When the API detects a face, it logs the identity, score, liveness result, blink count, movement, timestamp and optional coordinates. This includes unknown identities and failed liveness checks.

A history entry alone does not confirm attendance. For a positive result, check both a recognized name and `isLive: true` from `/recognize_live`. The returned confidence is a distance-based score, not a probability.

## Run the API locally

Use Python 3.10 and a virtual environment. The application calls `mp.solutions.face_mesh`, so use a MediaPipe build that includes the legacy Solutions API.

```bash
git clone https://github.com/ArtiMhaske34/FaceRecognition.git
cd FaceRecognition
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux.

```bash
python -m pip install -r Requirements.txt.txt "mediapipe==0.10.21" requests
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

InsightFace needs its model pack available locally and may download it on first use. The API initializes `FaceAnalysis` directly. Placing a standalone model file in the project root does not select it for inference.

Open [Swagger UI](http://127.0.0.1:8000/docs) to inspect the routes. To enroll yourself, run the [registration helper](register_face.py) from a second terminal with the same environment active.

```bash
python register_face.py
```

Press **Space** to capture a webcam image and enter your name when prompted. Use one person per frame for enrollment and live recognition.

## API reference

| Method | Route | Purpose |
| --- | --- | --- |
| POST | `/register` | Enroll with `name` and `image_base64` |
| POST | `/recognize_face` | Match a single `image` and return the distance when a face is found |
| POST | `/detect_face` | Legacy single-image recognition with a fixed live flag on detection |
| POST | `/recognize_live` | Analyze an ordered `images` array and optional `location` with `lat` and `lon` |
| GET | `/history` | Read the latest 50 attendance attempts, newest first |
| GET | `/video_feed` | Stream the server's webcam |
| GET | `/` | Serve `static/index.html` when present or return API status |

### Try a live recognition request

Capture a sequence of one consenting participant blinking and moving slightly. Save the frames as sequentially numbered JPEG files such as `frames/001.jpg` and `frames/002.jpg`. Include open, closed and reopened eyes.

```python
from base64 import b64encode
from pathlib import Path

import requests

frames = sorted(Path("frames").glob("*.jpg"))
if not frames:
    raise SystemExit("Add sequentially numbered JPEGs to frames/ first.")

images = [b64encode(path.read_bytes()).decode("ascii") for path in frames]
response = requests.post(
    "http://127.0.0.1:8000/recognize_live",
    json={"images": images},
    timeout=60,
)
response.raise_for_status()
print(response.json())
```

Look for `name`, `isLive`, `blinks` and `movement` in the response. A recognized person can still fail the liveness check.

## Notebook experiments

The notebook uses the Buffalo_L model pack, OpenCV, NumPy, MediaPipe, psutil and GPUtil. Install Jupyter and GPUtil separately if you plan to run it. Review cells before execution. One maintenance cell deletes an enrolled user's images and embedding, and the monitoring code assumes an NVIDIA GPU is available.

The recognition loop halves both frame dimensions, reducing input pixel count by **75%**. It runs Face Mesh every fifth frame, making **80% fewer Face Mesh calls** than processing every frame. These figures describe the workload. They do not measure end-to-end speed or accuracy.

### Separate model compression experiment

Dynamic INT8 quantization reduced the local ArcFace ONNX file from **174.38 MB to 43.79 MB**, a **74.9% reduction** in file size. The [original recognition model](https://drive.google.com/file/d/18NZd21VKdSWMw9VacqvRenmTR3bBTcef/view?usp=sharing) is available separately. The saved notebook logs show the original model. Inference speed and accuracy after quantization remain unverified.

A separate React Native and Expo attendance prototype used FastAPI and Firebase Firestore. The application documented here uses local files and requires no Firebase configuration.

## Data handling and limitations

- Keep `registered_faces/`, `embeddings_arcface.pkl`, `users.json` and `attendance.json` private. They can contain biometric data, names, timestamps and coordinates. Only load pickle files you trust.
- The notebook and API use the same embedding filename. Use separate working copies when comparing enrollment methods.
- Run locally with consenting participants. The API exposes registration, history and webcam routes without authentication.
- Blink and motion checks are experimental. Camera movement can affect the result, and replay resistance has not been established. Evaluate with labeled genuine and spoof attempts before relying on the system for access decisions.
