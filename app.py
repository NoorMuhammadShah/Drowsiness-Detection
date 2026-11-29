# Drowsiness detection web app (Streamlit).  Run with:  streamlit run app.py

import os, tempfile, subprocess
import cv2, numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib.pyplot as plt
import streamlit as st
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from torchvision import models


HERE = os.path.dirname(os.path.abspath(__file__))
# Put best_mobilenetv2_balanced.pt (made by the notebook, Part 3) next to this file, or set the env variable.
MOBILENET_FILE = os.environ.get('MOBILENET_FILE', os.path.join(HERE, 'best_mobilenetv2_balanced.pt'))
FACE_TASK = os.environ.get('FACE_TASK', os.path.join(HERE, 'face_landmarker.task'))
FACE_TASK_URL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
if not os.path.exists(FACE_TASK):                      # download the 4 MB MediaPipe model once
    import urllib.request
    urllib.request.urlretrieve(FACE_TASK_URL, FACE_TASK)
R_EYE = (33, 133, 159, 145)
L_EYE = (362, 263, 386, 374)
EAR_RATIO = 0.7
CNN_CLOSED_T = 0.5
BLINK_MAX_S = 0.5
PROLONGED_S = 1.5
WINDOW_S = 10
PERCLOS_T = 0.4
YAW_LO = 0.3
YAW_HI = 0.7
YAWN_MAR = 0.6
YAWN_MIN_S = 1.5
NOD_DELTA = 0.08
NOD_MIN_S = 1.5

def build_mobilenet(pretrained):
    """MobileNetV2 whose last layer is replaced by a 2-class output: 0 = open eye, 1 = closed eye.
    pretrained=True  -> start from ImageNet weights (used for training)
    pretrained=False -> empty model, we load our own saved weights into it"""
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.mobilenet_v2(weights=weights)
    net.classifier[1] = nn.Linear(1280, 2)
    return net


@torch.no_grad()
def p_closed(eye_crops):
    """For a list of 96x96 eye images: probability (0-1) that each eye is CLOSED."""
    x = torch.from_numpy(np.stack(eye_crops)).to(device).permute(0, 3, 1, 2).float() / 255
    scores = eye_model((x - MEAN) / STD)
    return torch.softmax(scores, 1)[:, 1].cpu().numpy()      # column 1 = "closed"


def get_landmarks(frame_bgr):
    """Run MediaPipe on one video frame. Returns the face landmarks, or None if no face is found."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    return result.face_landmarks[0] if result.face_landmarks else None


def eye_box(lm, eye, W, H):
    """Square box around one eye: (left, top, side) in pixels. Side = 1.6 x eye width."""
    pts = np.array([[lm[i].x * W, lm[i].y * H] for i in eye])    # landmarks are 0-1, so scale to pixels
    center = pts.mean(0)
    side = np.linalg.norm(pts[0] - pts[1]) * 1.6
    return int(center[0] - side / 2), int(center[1] - side / 2), int(side)


def crop_eye(frame, box):
    """Cut the eye out of the frame as a 96x96 grayscale-looking RGB image (like the training data).
    Returns None if the box is outside the frame or too small."""
    x, y, side = box
    x, y = max(0, x), max(0, y)
    crop = frame[y:y + side, x:x + side]
    if crop.size == 0 or min(crop.shape[:2]) < 10:
        return None
    gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (96, 96))
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def dist(lm, a, b, W, H):
    """Distance in pixels between landmark a and landmark b."""
    return np.hypot((lm[a].x - lm[b].x) * W, (lm[a].y - lm[b].y) * H)


def ear_of(lm, eye, W, H):
    """Eye aspect ratio = eyelid opening / eye width. Small = closed."""
    outer, inner, upper, lower = eye
    return dist(lm, upper, lower, W, H) / dist(lm, outer, inner, W, H)


def mar_of(lm, W, H):
    """Mouth aspect ratio = lip opening / mouth width. Large = mouth open."""
    return dist(lm, 13, 14, W, H) / dist(lm, 78, 308, W, H)


def yaw_of(lm):
    """Head turn: nose position between the left and right face edge. 0.5 = facing the camera."""
    return (lm[1].x - lm[234].x) / (lm[454].x - lm[234].x + 1e-6)


def pitch_of(lm):
    """Head tilt: nose position between forehead and chin. Changes when the head tilts up or down."""
    return (lm[1].y - lm[10].y) / (lm[152].y - lm[10].y + 1e-6)


def analyze_video(path, progress=None):
    """Measure every frame of a video. Returns (table, fps, (width, height)).
    `progress` is an optional function that receives a number from 0 to 1 (used by the web app)."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    rows, i, W, H = [], 0, 0, 0

    while True:
        ok, frame = cap.read()
        if not ok:                                  # end of video
            break
        H, W = frame.shape[:2]

        pc = ear = yaw = mar = pitch = np.nan       # stay empty if no face is found
        boxes = None
        lm = get_landmarks(frame)
        if lm is not None:
            boxes = [eye_box(lm, R_EYE, W, H), eye_box(lm, L_EYE, W, H)]
            ear = (ear_of(lm, R_EYE, W, H) + ear_of(lm, L_EYE, W, H)) / 2     # average of both eyes
            yaw, mar, pitch = yaw_of(lm), mar_of(lm, W, H), pitch_of(lm)
            crops = [crop_eye(frame, b) for b in boxes]
            if all(c is not None for c in crops):
                pc = float(p_closed(crops).mean())                            # CNN opinion, both eyes

        rows.append({'t': i / fps, 'p_closed': pc, 'ear': ear, 'yaw': yaw,
                     'mar': mar, 'pitch': pitch, 'boxes': boxes})
        i += 1
        if progress and i % 10 == 0:
            progress(min(i / total_frames, 1.0))
    cap.release()
    return pd.DataFrame(rows), fps, (W, H)


def add_temporal(d, fps, ratio=EAR_RATIO, yaw_lo=YAW_LO, yaw_hi=YAW_HI, use_cnn=False,
                 prolonged_s=PROLONGED_S, window_s=WINDOW_S, perclos_t=PERCLOS_T):
    d = d.copy()

    # 1) Head turned away?
    d['away'] = (d.yaw < yaw_lo) | (d.yaw > yaw_hi)

    # 2) This person's normal open-eye EAR = the top 10% of EAR values while facing the camera.
    #    The "closed" threshold is a fraction of it, so it adapts to every face.
    ear = d.ear.interpolate(limit_direction='both')                # fill frames where no face was found
    facing = ear[~d.away]
    base = (facing if len(facing) else ear).quantile(0.9)
    thr = ratio * base

    # 3) Closed frames, cleaned: filling 1-frame gaps stops one closure being split into two
    raw_closed = (ear < thr) & ~d.away
    cleaned = raw_closed.astype(float).rolling(3, center=True, min_periods=1).max()
    cleaned = cleaned.rolling(3, center=True, min_periods=1).min().astype(bool)
    d['closed'] = cleaned & ~d.away

    # 4) Smoothed CNN probability (median of 9 frames)
    d['p_smooth'] = (d.p_closed.interpolate(limit_direction='both')
                     .rolling(9, center=True, min_periods=1).median())

    # 5) How long has the eye been closed in a row (seconds)?
    run, runs = 0, []
    for is_closed in d.closed:
        run = run + 1 if is_closed else 0
        runs.append(run)
    d['closed_dur'] = np.array(runs) / fps

    # 6) PERCLOS = share of time with eyes closed in a sliding window
    win = int(window_s * fps)
    d['perclos'] = d.closed.astype(float).rolling(win, min_periods=win).mean()

    # 7) Warning rule
    prolonged = d.closed_dur >= prolonged_s
    if use_cnn:                                                    # optional: CNN must agree
        prolonged = prolonged & (d.p_smooth > CNN_CLOSED_T)
    d['warning'] = prolonged | (d.perclos >= perclos_t)

    d['thr'], d['base'] = thr, base                                # keep for plots and reports
    return d


def count_events(d, fps, prolonged_s=PROLONGED_S, blink_max_s=BLINK_MAX_S):
    """Split every eye closure by length. Returns (blinks, slow closures, prolonged closures)."""
    blinks = slow = prolonged = run = 0
    for is_closed in list(d.closed) + [False]:         # extra False ends a closure at the last frame
        if is_closed:
            run += 1
        else:
            if run > 0:                                # a closure just ended
                seconds = run / fps
                if seconds >= prolonged_s:   prolonged += 1
                elif seconds <= blink_max_s: blinks += 1
                else:                        slow += 1
            run = 0
    return blinks, slow, prolonged


def write_video(path, d, fps, size, out_path):
    """Copy the video and draw on every frame: eye boxes, status text and a red warning banner."""
    cap = cv2.VideoCapture(path)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    for r in d.itertuples():                        # one table row = one frame
        ok, frame = cap.read()
        if not ok:
            break
        color = (0, 0, 255) if r.closed else (0, 200, 0)          # red = closed, green = open (BGR)
        if r.boxes is not None:
            for x, y, side in r.boxes:
                cv2.rectangle(frame, (x, y), (x + side, y + side), color, 2)

        if np.isnan(r.ear):   text = "no face"
        elif r.away:          text = "head turned"
        else:                 text = f"EAR={r.ear:.2f}  closed {r.closed_dur:.1f}s"
        if getattr(r, 'yawn', False): text += "  YAWN"          # these columns only exist after add_extras
        if getattr(r, 'nod', False):  text += "  HEAD NOD"
        cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        if r.warning:
            cv2.rectangle(frame, (0, size[1] - 70), (size[0], size[1]), (0, 0, 255), -1)
            cv2.putText(frame, "POSSIBLE DROWSINESS WARNING", (20, size[1] - 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        writer.write(frame)
    cap.release()
    writer.release()


def save_annotated_video(path, d, fps, size, out_path):
    """write_video + convert with ffmpeg so the file plays in browsers and media players."""
    temp_file = tempfile.mktemp(suffix='.mp4')
    write_video(path, d, fps, size, temp_file)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', temp_file,
                    '-vcodec', 'libx264', '-pix_fmt', 'yuv420p', out_path])
    os.remove(temp_file)
    print("saved:", out_path)



@st.cache_resource
def load_models():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = build_mobilenet(pretrained=False)
    net.load_state_dict(torch.load(MOBILENET_FILE, map_location=dev))
    net = net.to(dev).eval()
    lmk = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=FACE_TASK),
        running_mode=vision.RunningMode.IMAGE, num_faces=1))
    return dev, net, lmk

device, eye_model, landmarker = load_models()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)



st.title("Video Drowsiness Detection")
st.caption("Detects visual signs of possible drowsiness. It is not a medical diagnosis and cannot guarantee accident prevention.")

# Sidebar sliders
with st.sidebar:
    st.header("Settings")
    ratio = st.slider("Closed threshold (fraction of open-eye EAR)", 0.4, 0.95, 0.7, 0.05)
    yaw_lo = st.slider("Head turned left below", 0.1, 0.5, 0.3, 0.05)
    yaw_hi = st.slider("Head turned right above", 0.5, 0.9, 0.7, 0.05)
    prolonged_s = st.slider("Prolonged closure (seconds)", 0.5, 5.0, 1.5, 0.5)
    blink_max_s = st.slider("Max blink length (seconds)", 0.2, 1.0, 0.5, 0.1)
    window_s = st.slider("PERCLOS window (seconds)", 5, 60, 10, 5)
    perclos_t = st.slider("PERCLOS warning threshold", 0.1, 0.9, 0.4, 0.05)
    use_cnn = st.checkbox("Require CNN to confirm prolonged closures", value=False)

uploaded = st.file_uploader("Upload a video", type=['mp4', 'avi', 'mov', 'mkv'])

if uploaded is not None and st.button("Analyze"):
    # Save the upload to a temporary file
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, uploaded.name)
    with open(path, 'wb') as f:
        f.write(uploaded.read())

    # Analyse it (same functions as the notebook)
    bar = st.progress(0.0, text="Analyzing frames...")
    d, fps, size = analyze_video(path, progress=bar.progress)
    bar.progress(1.0)
    d = add_temporal(d, fps, ratio=ratio, yaw_lo=yaw_lo, yaw_hi=yaw_hi, use_cnn=use_cnn,
                     prolonged_s=prolonged_s, window_s=window_s, perclos_t=perclos_t)
    base, thr = d.base.iloc[0], d.thr.iloc[0]
    blinks, slow, prolonged = count_events(d, fps, prolonged_s, blink_max_s)

    # Numbers
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Duration (s)", f"{len(d) / fps:.1f}")
    c2.metric("Blinks", blinks)
    c3.metric("Slow closures", slow)
    c4.metric("Prolonged closures", prolonged)
    c5.metric("Warning time (s)", f"{d.warning.sum() / fps:.1f}")
    st.write(f"Face found in {d.ear.notna().mean() * 100:.0f}% of frames. "
             f"Head turned in {d.away.mean() * 100:.0f}% of frames. "
             f"Open-eye EAR {base:.3f}, closed threshold {thr:.3f}.")
    if d.warning.any():
        st.error("Possible drowsiness indicators were detected in this video.")
    else:
        st.success("No drowsiness warning was triggered.")

    # Plots
    fig, ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
    ax[0].plot(d.t, d.ear, label='EAR')
    ax[0].axhline(thr, color='gray', ls='--', label='closed threshold')
    ax[0].fill_between(d.t, d.ear.min(), d.ear.max(), where=d.warning, color='red', alpha=0.2, label='warning')
    ax[0].legend(loc='upper right')
    ax[0].set_title('Eye aspect ratio (low = closed)')
    ax[1].plot(d.t, d.yaw, color='purple')
    ax[1].axhline(yaw_lo, color='gray', ls='--')
    ax[1].axhline(yaw_hi, color='gray', ls='--')
    ax[1].set_title('Head turn (0.5 = facing camera)')
    ax[2].plot(d.t, d.p_smooth, color='orange')
    ax[2].set_title('CNN p(closed), smoothed')
    ax[2].set_xlabel('seconds')
    plt.tight_layout()
    st.pyplot(fig)

    # Annotated video and downloads
    final = os.path.join(tmp, 'annotated.mp4')
    save_annotated_video(path, d, fps, size, final)
    st.video(final)
    st.download_button("Download annotated video", open(final, 'rb'), "annotated.mp4")
    st.download_button("Download results CSV", d.drop(columns=['boxes']).to_csv(index=False), "results.csv")
