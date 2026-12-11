# Attention-Gated Face Detector

Real-time webcam face and gaze attention checker built with OpenCV and MediaPipe Face Landmarker. It accepts frames when facing and looking toward the camera, and rejects frames when looking away or no face is detected.

## Setup

Install dependencies with:

    pip install -r requirements.txt

Make sure `face_landmarker.task` is in the same folder as `attention_gate.py`.

## Run

Run the script with:

    python attention_gate.py

On Windows, you can also run:

    py .\attention_gate.py

### Controls
- `c` - Calibrate straight-ahead head/gaze baseline
- `q` - Quit
