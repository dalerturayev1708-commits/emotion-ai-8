# EMOTION AI 8 — Real-Time Facial Expression Recognition

A complete AI application that learns **8 facial expressions** from photographs and recognises them live
from a webcam. The included model was trained on the public **FER-2013** dataset (7 of the 8 classes; *Sigma*
needs photos of its own) and reaches **69.5 % test accuracy**. It contains a dataset validator, a leakage-free data splitter, three CNN
architectures (trained and compared on the same split), a full evaluation suite, real-time webcam
inference, and a dashboard with a presentation mode.

| # | Class    | Uzbek    | Folder             |
|---|----------|----------|--------------------|
| 1 | Angry    | Jahldor  | `dataset/angry`    |
| 2 | Neutral  | Neytral  | `dataset/neutral`  |
| 3 | Sad      | Xafa     | `dataset/sad`      |
| 4 | Happy    | Xursand  | `dataset/happy`    |
| 5 | Sigma    | Sigma    | `dataset/sigma`    |
| 6 | Disgust  | Nafrat   | `dataset/disgust`  |
| 7 | Fear     | Qo'rquv  | `dataset/fear`     |
| 8 | Surprise | Hayrat   | `dataset/surprise` |

> **Important.** The system estimates which facial *expression* is visible. Facial expressions are not a
> reliable indicator of what a person actually feels. All percentages are model estimates.

## Ishga tushirish (Windows)

1. [Python 3.10–3.13](https://www.python.org/downloads/) o'rnating (o'rnatishda **"Add python.exe to PATH"** belgisini qo'ying).
2. Loyihani yuklab oling: yashil **Code → Download ZIP** tugmasi, keyin arxivni oching
   (yoki `git clone https://github.com/dalerturayev1708-commits/emotion-ai-8.git`).
3. **`start_backend.bat`** ni ikki marta bosing. Birinchi safar u kerakli hamma narsani o'zi o'rnatadi
   (5–15 daqiqa, internet kerak), keyin sayt brauzerda o'zi ochiladi: <http://localhost:8000>.
4. **Live Detection → START CAMERA** ni bosing va kameraga ruxsat bering.

Keyingi safarlar ham faqat `start_backend.bat` (bir necha soniya). To'xtatish uchun uning qora oynasini yoping.

---

## 1. Project overview

```
 your photos ─► scan & validate ─► participant-level split ─► face detection & crop (224×224)
                                                                     │
       live webcam ◄── calibrated probabilities ◄── best CNN ◄── train & compare CNNs ─► evaluate
```

* **Dataset loading** – scans the 8 folders automatically, decodes every image, detects corrupted or
  unsupported files, exact duplicates (SHA-256), near duplicates (perceptual hash), photos placed in two
  classes, tiny / blurry / dark images, and checks class balance. Results are cached, so a refresh only
  analyses new files.
* **Private dataset** – the website never shows the photos, their names or any dataset statistics, and the backend
  has no route that returns them (`backend/api/public.py` strips such fields). The details stay in `backend/artifacts/`.
* **No data leakage** – the split is done by **participant** (all photos of one person go to exactly one of
  train / validation / test), near-duplicates are always kept together, and the split is *incremental*:
  adding photos later never moves existing photos between splits.
* **Same preprocessing for training and live use** – MediaPipe finds the face, a square crop with 25 %
  margin is resized to 224×224 RGB. Normalisation happens inside each model.
* **Models** (TensorFlow / Keras): a custom residual separable-conv **CNN** trained from scratch,
  **MobileNetV2** and **EfficientNetB0** with ImageNet transfer learning + fine-tuning. Batch norm,
  dropout, augmentation, class weights, early stopping, learning-rate reduction and checkpointing are built in.
* **Evaluation** – accuracy, precision, recall, F1 (per class, macro, weighted), confusion matrix,
  top-2 accuracy, and **temperature-scaling calibration** fitted on the validation
  set so the live percentages are calibrated probabilities.
* **Live detection** – the browser streams webcam frames over a WebSocket; the backend detects the face,
  runs the CNN and returns 8 probabilities (smoothed with an exponential moving average that still sums to
  100 %). Frames are processed in memory only and never stored.
* **AI Mood Reactions** – "EMOTION BOT" reacts to a *stable change* of the detected expression with an
  animated GIF, a funny Uzbek line and an Uzbek voice (see section 11).

### Project structure

```
emotion-ai-8/
├── dataset/                  ← PUT YOUR PHOTOS HERE (one folder per class)
├── backend/
│   ├── main.py               FastAPI app (REST + WebSocket, serves the built dashboard)
│   ├── api/                  routes: training, models/runs, live WebSocket, system
│   ├── dataset/              scanner.py (validation) · splitter.py · preprocess.py (face crops) · check.py (CLI)
│   ├── detection/            face_detector.py (MediaPipe / OpenCV) · predictor.py · live.py
│   ├── models/               architectures.py · registry.py · best_emotion_model.keras (after training)
│   ├── training/             pipeline.py (tf.data + augmentation) · trainer.py · train.py (CLI)
│   ├── evaluation/           evaluator.py (metrics + calibration) · evaluate.py (CLI)
│   ├── utils/                config.py (paths, classes) · settings.py · io.py
│   └── artifacts/            scan cache, split, face-crop cache, training runs (generated)
├── reactions/                AI Mood Reactions: phrases.json · gifs/<class>/ · audio/ (Uzbek voice) · tools/
├── frontend/                 React + Vite dashboard (vanilla CSS, Recharts, Lucide icons)
│   └── src/  components/ pages/ hooks/ services/ context/ styles/ App.jsx main.jsx
├── requirements.txt
├── requirements-tts.txt      optional: only to regenerate the Uzbek voice files
└── README.md
```

---

## 2. How our custom dataset is collected

1. **Get consent first.** Every person photographed must agree that their photos are used for this project.
2. Take **original photos** with a phone or camera: face clearly visible, roughly frontal, good light.
   For each person, record all 8 expressions with some variety (slight head turns, different lighting,
   with/without glasses). "Sigma" is our own playful expression category — agree as a team what it looks
   like and pose it consistently.
3. Aim for **300–500 photos per class** (2 400–4 000 in total), from as many different people as possible.
   More people matters more than more photos of the same person.
4. **Never** download an existing emotion dataset and add it — the project uses only our own photos.

## 3. How to organise the images

Put each photo into the folder of its class. Start the file name with the **participant ID**
(`p01_`, `p02_`, …) **or** put each person's photos in a sub-folder — this is what enables the
leakage-free split:

```
dataset/
  angry/      p01_angry_001.jpg   p01_angry_002.jpg   p02_angry_001.jpg ...
  neutral/    p01_neutral_001.jpg ...
  happy/      p03/IMG_2031.jpg     p03/IMG_2032.jpg   ← sub-folder name = participant
  sad/  sigma/  disgust/  fear/  surprise/
```

* Supported formats: **JPG, JPEG, PNG, BMP, WEBP** (HEIC/GIF/TIFF are reported as unsupported — convert them).
* Phone photos are rotated correctly (EXIF orientation is applied).
* The ID pattern is the backend setting `participant_regex` (default `^(p\d+)[_\-\s]`, see `backend/utils/settings.py`).
* You can add photos at any time; the next training run scans them (or use `python -m dataset.check`).

### Datasets that come with their own split (e.g. FER-2013)

A dataset with `train/` and `test/` folders is also understood – put it into `dataset/` as it is:

```
dataset/
  train/  angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/
  test/   angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/
```

* The given **test** folder stays the test set; **validation** (10 %) is carved out of `train/`
  (a `val/` or `validation/` folder is used instead if present).
* Small images (≤ 100 px, e.g. FER-2013's 48×48) are treated as ready-made face crops – no face detection;
  48 px is the minimum size. The Model Training page then recommends a **96 px** input size (fast on CPU).
* If the photos are grayscale, the live camera crop is converted to grayscale too, and framed like the
  training crops (margin 0.17, measured on FER-2013 with MediaPipe), so live input looks like training input.
* A class without images (FER-2013 has no **Sigma**) is reported as a warning; the model is trained on the
  other classes, never predicts the missing one (its probability is 0 %), and averages are computed over the
  classes that have test images.
* Exact duplicates are removed, also across train and test, so the test set can be slightly smaller than the
  original one (FER-2013: 6 559 of 7 178 test images remain) – compare results with that in mind.

**Current project dataset:** `dataset/train` + `dataset/test` contain **FER-2013** (Goodfellow et al., 2013,
"Challenges in Representation Learning", Kaggle), 35 887 grayscale 48×48 face images in 7 classes.
It is a public dataset, not our own photographs – name it as the data source in the report and presentation.

Check the dataset from the terminal (inside `backend/`):

```powershell
..\.venv\Scripts\python -m dataset.check            # scan + validation report
..\.venv\Scripts\python -m dataset.check --split    # also build the train/validation/test split
```

## Quick start (after `git clone`)

The repository already contains the trained model (`backend/models/best_emotion_model.keras`, test accuracy 69.5 %),
the BlazeFace face detector and all reactions, so no training is needed to use the app:

Double-click **`start_backend.bat`**. On the first run it finds Python 3.10–3.13, creates `.venv`, installs
`requirements.txt` and then starts the server and opens <http://localhost:8000>; later runs start in seconds.
The built dashboard (`frontend/dist`) is in the repository, so Node.js is only needed to change the frontend.
Set `EMOTION_PORT` to use another port. Manual equivalent:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
cd backend; ..\.venv\Scripts\python -m uvicorn main:app --port 8000
```

The training photos are **not** in the repository. To train again, put a dataset into `dataset/` (section 3).

## 4. Install dependencies

Requirements: **Python 3.10–3.13** and **Node.js 18+**. No GPU is needed — everything runs on a CPU.

```powershell
cd emotion-ai-8

# Python backend
python -m venv .venv
.\.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# React dashboard
cd frontend
npm install
cd ..
```

On first use the backend downloads two small public model files (needs internet once):
MediaPipe's BlazeFace face detector (~230 KB, to `backend/models/face_detector/`) and the ImageNet
weights for MobileNetV2 / EfficientNetB0 (~9 / ~16 MB, Keras cache). Offline, face detection falls back
to OpenCV and transfer models train from scratch (the dashboard says so).

## 5. Train the model

**From the dashboard:** open **Model Training**, select one or more architectures (select *Custom CNN* and
*MobileNetV2* to compare them), adjust epochs / batch size / learning rate / optimizer, and press
**Start training**. You see the phase, epoch and batch progress, live accuracy/loss curves and logs.
When the job ends, the run with the best **validation** accuracy is saved as
`backend/models/best_emotion_model.keras` (+ `class_names.json`, `model_info.json`) and the live
detector reloads it automatically. If the active model was validated on the same split and is better, it stays active.

**From the terminal** (inside `backend/`, venv active):

```powershell
python -m training.train --arch custom_cnn mobilenetv2                       # compare two models
python -m training.train --arch mobilenetv2 --epochs 25 --fine-tune-epochs 10 --batch-size 32 --lr 1e-3
python -m training.train --arch efficientnetb0 --optimizer adamw --lr 5e-4
python -m training.train --help                                              # all options
```

Typical CPU times for ~3 000 images: MobileNetV2 ≈ 1–2 min per epoch, custom CNN ≈ 2–3 min per epoch,
EfficientNetB0 noticeably slower. Every run is stored in `backend/artifacts/runs/<run-id>/`
(config, history, model, evaluation) and listed in the dashboard, where any run can be activated.

### Stronger model for FER-2013 (GPU, `backend/training_gpu/`)

TensorFlow cannot use an NVIDIA card on native Windows, so the larger networks are trained with PyTorch in a
separate environment and then converted to a normal `.keras` run. The app itself still runs on the CPU.

```powershell
.venv\Scripts\python backend\training_gpu\prepare_data.py D:\emotion-gpu\fer48.npz    # train + validation only, no test images
D:\emotion-gpu\py\python.exe backend\training_gpu\train.py --data D:\emotion-gpu\fer48.npz --out D:\emotion-gpu\runs\vgg --arch vgg --epochs 60
D:\emotion-gpu\py\python.exe backend\training_gpu\train.py --data D:\emotion-gpu\fer48.npz --out D:\emotion-gpu\runs\resnet --arch resnet --epochs 50 --seed 7
.venv\Scripts\python backend\training_gpu\export.py D:\emotion-gpu\runs\vgg D:\emotion-gpu\runs\resnet --flip --promote   # convert, evaluate, activate if better
```

* `vgg` (10 M parameters) and `resnet` (11 M, ResNet-18 layout) are trained **from scratch** on 48×48 faces with flips,
  rotation, zoom, shifts, brightness/contrast, random erasing, mixup, label smoothing, SGD with a cosine learning rate
  and averaged (EMA) weights. Several run folders given to `export.py` become one averaged ensemble.
* GPU environment used here: Python 3.12, `torch==2.4.1`, `torch-directml==0.2.5.dev240914` (a CUDA build of PyTorch also works).
* The best epoch and the final combination are chosen on the **validation** split. Test images are never used for a
  choice; each activated model is only reported on them.
* For an ensemble the dashboard's training curves show its first member (VGG).

| Model (FER-2013, 7 classes, no Sigma) | Validation acc. | Test acc. (6 559 images) | Test macro F1 |
|---|---|---|---|
| MobileNetV2, 96 px, CPU | 55.3 % | 56.1 % | 0.500 |
| VGG-48 + mirror averaging | 69.4 % | 68.5 % | 0.632 |
| **VGG-48 + ResNet-48 + mirror averaging (active)** | **70.7 %** | **69.5 %** | **0.653** |

FER-2013 labels are noisy: human accuracy is commonly quoted as about 65 %, the best published results are about 73–76 %.

## 6. Evaluate the model

Evaluation runs automatically at the end of training on the **held-out test split** (people never seen
in training). To re-run it (e.g. after adding photos — new people go to the splits without moving old ones):

```powershell
python -m evaluation.evaluate --list                 # list runs (* = active)
python -m evaluation.evaluate                        # evaluate the active model
python -m evaluation.evaluate --run <run-id>
```

The **Model Evaluation** page shows the confusion matrix (percentages), per-class precision / recall / F1, calibration
(temperature, ECE before/after) and a comparison of all runs. Image counts and the misclassified files are only in
`backend/artifacts/runs/<run-id>/evaluation.json`. Nothing is shown before a real evaluation exists.

## 7. Start the backend

```powershell
cd backend
..\.venv\Scripts\python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

On Windows you can also double-click `start_backend.bat` (it also sets everything up on the first run) and
`start_frontend.bat` for the development dashboard.
API docs: <http://127.0.0.1:8000/docs>. The backend starts without a dataset or model and reports what
is missing.

## 8. Start the frontend

Development (hot reload) — in a second terminal:

```powershell
cd frontend
npm run dev
```

Open <http://localhost:5173>. Vite proxies `/api` and `/ws` to the backend on port 8000.

Single-server mode (good for the classroom): build once, then only the backend is needed:

```powershell
cd frontend
npm run build
cd ..\backend
..\.venv\Scripts\python -m uvicorn main:app --port 8000
```

and open <http://localhost:8000>. Use this address too when another project already occupies port 5173.

## 9. Real-time webcam detection

1. Train a model first (otherwise the live view shows the face box but no probabilities).
2. Open **Live Detection** and press **START CAMERA**; allow camera access when the browser asks.
   Pick a different camera from the drop-down if you have several.
3. The face box, top expression, confidence indicator and the 8 percentage bars update continuously;
   **NO FACE DETECTED** appears when no face is visible. FPS and latency are shown in the HUD.
4. **Smoothing** (0–0.9) controls how steady the bars are. Low top probabilities are labelled *uncertain*.
5. **Demo Mode** (sidebar button) shows a full-screen presentation layout with the live camera, large
   probability bars, the live chart, model information and the real evaluation metrics.
   Press the expand icon for browser full screen.
6. **Analytics** summarises the predictions of the current session (distribution, timeline, trends). It is
   kept only in the browser tab.

Camera troubleshooting: the page must be opened via `http://localhost` (or HTTPS) — browsers block
cameras on plain `http://<IP-address>`. "Permission denied" → allow the camera in the address bar.
"Camera in use" → close Zoom/Teams/other apps.

## 10. Limitations and ethical considerations

* **Expressions ≠ emotions.** People can smile while sad or look neutral while angry. The model only
  estimates which of 8 trained expression categories the visible face resembles.
* **Small, homogeneous data.** A few dozen people cannot represent all ages, skin tones, cultures, lighting
  conditions or cameras. Expect lower accuracy for people and conditions not in the dataset; report the
  test-set metrics, not impressions from the demo.
* **"Sigma" is a playful, team-defined category,** not a scientific expression.
* **Posed vs. spontaneous.** Training photos are posed; spontaneous expressions are subtler.
* **Consent & privacy.** Use only photos of people who agreed. The app never stores webcam frames; the
  dataset stays on your computer. Delete a person's photos if they withdraw consent.
* **No high-stakes use.** Do not use the system to judge, grade, hire, monitor or diagnose anyone.

## 11. AI Mood Reactions (EMOTION BOT)

Open **AI Reactions** in the sidebar (a compact panel is also on *Live Detection* and in *Demo Mode*).
While the camera runs, EMOTION BOT reacts when the detected expression **changes and stays stable**:

1. frames whose top probability is below the **minimum confidence** (default 50 %) are ignored;
2. the same expression must win **6 consecutive frames and at least 0.7 s**;
3. it must differ from the expression the bot last reacted to (no reaction frame after frame);
4. at least the **cooldown** (default 5 s) has passed and the previous line has finished.

Then a random line and a random GIF of that class are picked (a "shuffle bag": never the same one twice
in a row) and the line is spoken. All thresholds, the cooldown, volume, speed, mute and an on/off switch
are on the AI Reactions page (stored in the browser). The *Try a reaction* buttons preview each class without a camera.

The bot jokes about the **visible expression the model predicts** – it never claims to know how someone feels.

**Files** – everything lives in `reactions/` and is re-read when you press *Reload* (no restart):

| What | Where |
|---|---|
| Uzbek lines (5 per class; edit freely) | `reactions/phrases.json` |
| GIFs (any number per class; `.gif`, `.webp`, `.png`, or short `.mp4` / `.mov` / `.webm` videos, played silently) | `reactions/gifs/<class>/` |
| Pre-generated Uzbek voice + manifest | `reactions/audio/` |

The 24 included GIFs (3 per class) are **original animations of our own robot mascot**, drawn by
`reactions/tools/generate_gifs.py` – free to use. If you add GIFs from the internet, only use ones whose
licence allows it (e.g. your own, CC0, or GIPHY/Tenor content used under their terms). The robot GIFs
(`emotionbot_*`) are shown only in classes where you have not added files of your own. A class without any
file falls back to an animated emoji.

**Uzbek voice – what is actually supported.** Windows and the browsers on this machine ship **no Uzbek
voice** (the Web Speech API listed only English voices). The app therefore uses, in this order (*Auto*):

1. **Recorded Uzbek voice** – every line in `phrases.json` was synthesised offline with Meta's open
   **MMS-TTS Uzbek** model (`facebook/mms-tts-uzb-script_cyrillic`, VITS, 16 kHz). The model reads Cyrillic,
   so the script transliterates the Latin text first (English words such as "boss", "AI" are respelled the way
   an Uzbek speaker says them). Licence: **CC-BY-NC 4.0 – non-commercial use** (fine for this university project).
   It is a synthetic voice: clearly understandable but not as natural as a human speaker.
2. **Browser voice** – if your OS/browser has a voice whose language is Uzbek (`uz-*`, e.g. a Microsoft Edge
   online voice), it is offered in the voice selector and used for lines without a recording.
3. **Text only** – otherwise the line is shown but not spoken. A non-Uzbek voice is never used automatically.

The page always shows which voice is actually in use, and the status of each reaction (speaking / spoken /
muted / text only / blocked by the browser).

**After editing `phrases.json`, regenerate the voice** (one-time setup ~1 GB, separate venv so PyTorch does
not touch the TensorFlow environment):

```powershell
python -m venv .venv-tts
.venv-tts\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv-tts\Scripts\python -m pip install -r requirements-tts.txt
.venv-tts\Scripts\python reactions\tools\generate_voice.py          # only new/changed lines are synthesised
.venv-tts\Scripts\python reactions\tools\generate_voice.py --show   # just print the Cyrillic transliteration
```

Audio files are keyed by a hash of the exact line, so an edited line never plays stale audio (until it is
regenerated, that line uses the browser voice or text only). To redraw the GIFs:
`.venv\Scripts\python reactions\tools\generate_gifs.py`.

## Testing checklist

| What | How |
|---|---|
| Dataset validation | put a few photos in two classes, a duplicate, a `.txt` and a broken `.jpg` → `python -m dataset.check` (inside `backend/`) reports them |
| Split without leakage | name files `p01_…`, `p02_…` (≥ 3 people) → `python -m dataset.check --split` reports a participant-level split |
| Training | Model Training → MobileNetV2, 3 epochs → curves, logs and a new run appear |
| Evaluation | Model Evaluation shows confusion matrix + report for that run |
| Webcam | Live Detection → START CAMERA → face box + bars; cover the camera → NO FACE DETECTED |
| Error handling | deny camera permission → clear message; stop the backend → "Backend offline" |
| AI Reactions | AI Reactions → *Try a reaction* → GIF + Uzbek line + voice; Mute → "Muted - text only"; START CAMERA and hold an expression → one reaction, then "already reacted" until the expression changes |

## Troubleshooting

* **Training is slow** – use MobileNetV2, batch size 32, image size 160 or 192, fewer epochs.
* **Many "no detectable face" images** – photos are too far away or faces are cut off; crop them closer.
* **`tensorflow` install fails** – use 64-bit Python 3.10–3.13 and upgrade pip: `python -m pip install -U pip`.
* **Port in use** – start uvicorn with `--port 8001` and set the backend URL on the Settings page.
