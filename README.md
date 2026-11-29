# Video-Based Drowsiness Detection
Deep Learning (Fall 2026) - Sukkur IBA University - Final Project

Detects **visual signs of possible drowsiness** in a video: eye closures (blink vs. slow vs. prolonged),
PERCLOS (share of time eyes are closed), yawns and head nods.
It is **not** a medical diagnosis and cannot guarantee accident prevention.

## How it works
1. An ImageNet-pretrained **MobileNetV2** is fine-tuned to classify eye crops as open / closed
   (MRL Eye Dataset, split **by person** so test subjects are never seen in training).
2. **MediaPipe Face Landmarker** finds the face in each video frame. From the landmarks we compute
   EAR (eye openness), MAR (mouth opening), yaw and pitch (head turn / tilt).
3. **Temporal rules** turn these per-frame signals into counts and warnings.
   Thresholds are listed in the report (Table 3) and at the top of the notebook (Part 5.3).

## What is in this folder
| File | Purpose |
|---|---|
| `app.py` | Streamlit web app: upload a video, adjust thresholds, get plots, counts and an annotated video |
| `requirements.txt` | Python packages for the app |
| `figures/` | Confusion matrix, model comparison chart, video signal plots, pipeline diagram |
| `results/` | Test metrics, training log, model comparison table, video analysis report, frame-level check |

Submitted separately: the final report (PDF) and the Colab notebook with outputs (`Drowsiness_Project*.ipynb`).
Not included (too large): the dataset and the trained weights.

## Run the notebook (Google Colab, recommended)
1. Open the notebook in Colab and choose **Runtime > Change runtime type > T4 GPU**.
2. Create the Drive folder `MyDrive/drowsiness_project` containing `archive.zip` (the MRL Eye Dataset from Kaggle),
   `split.csv` (columns `path`, `subject`, `label`) and the video(s) to analyse.
3. Run the cells from top to bottom. Training takes a few minutes on a T4 (about 10 s per epoch).
   The trained model is saved as `best_mobilenetv2_balanced.pt` in the Drive folder.

## Run the web app locally
```bash
pip install -r requirements.txt
# put best_mobilenetv2_balanced.pt (created by the notebook) in the same folder as app.py
streamlit run app.py
```
- The 4 MB MediaPipe model (`face_landmarker.task`) is downloaded automatically on first start (needs internet).
- `ffmpeg` must be installed to create the annotated video (https://ffmpeg.org).
- To use other file locations: set the environment variables `MOBILENET_FILE` and `FACE_TASK`.

## Dataset and credits
- MRL Eye Dataset (Media Research Lab), used via its Kaggle version: 84,898 eye images, 37 subjects.
- MobileNetV2 (Sandler et al., 2018), MediaPipe (Lugaresi et al., 2019), PyTorch, OpenCV, Streamlit.
