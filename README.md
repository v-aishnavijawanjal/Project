# 🌾 कृषि मित्र (Krishi Mitra) — AI-Based Smart Farming System
Crop Disease Detection, Prevention & Crop Yield Prediction — BTech CSE Project

A Flask web app with optional farmer login, backed by two ML components:

| Component | Model | Status |
|---|---|---|
| **Crop Yield Prediction** | Random Forest Regressor, trained on `data/crop_yield.csv` (19,689 real records) | ✅ Trained and working now (R² ≈ 0.99) |
| **Crop Disease Detection** | MobileNetV2 transfer-learning CNN (38 classes) | ⚙️ Training script ready — run it on your 54,000-image dataset (see Section 3) |
| **Farmer Login/History** | Session-based auth (SQLite) | ✅ Working — fully optional, guests can use everything |

---

## 1. Quick start

```bash
cd smart-farming-system
pip install -r requirements.txt
python app.py
```
Open **http://127.0.0.1:5000**

---

## 2. Login system

- `/register` — sign up with Name + Phone Number + Password
- `/login` — log in
- `/logout` — log out
- `/history` — logged-in farmer's saved disease checks & yield predictions

**Login is never mandatory.** Anyone can use disease detection and yield
prediction as a guest. Logging in only additionally saves each result to
that farmer's personal history (SQLite file, auto-created at `data/app.db`).
Passwords are hashed with Werkzeug's `generate_password_hash` — never stored
in plain text.

---

## 3. Training the real disease detection CNN (your 54,000-image dataset)

You already have the dataset — since this sandbox has no internet access and
CNN training over 54k images needs a GPU to be practical, train it on
**Google Colab** (free GPU, mounts your Google Drive directly):

1. Upload your dataset to Google Drive — either as a folder already split
   into one sub-folder per class, or as a single zip file.
2. Open `colab/train_disease_model_colab.ipynb` in Google Colab
   (colab.research.google.com → File → Upload notebook).
3. Runtime → Change runtime type → **GPU**.
4. Edit the one path variable near the top (`DATASET_ZIP` or `DATASET_FOLDER`)
   to match where you put your dataset in Drive.
5. Run all cells. For 54,000 images this takes roughly 20-40 minutes on
   Colab's free GPU.
6. It saves `disease_model.h5` and `disease_classes.json` to a
   `krishi_mitra_trained_model` folder in your Drive. Download both files
   from Drive and copy them into your project's `ml/` folder (overwrite the
   existing `ml/disease_classes.json`).
7. Restart `python app.py`. **The app automatically detects `disease_model.h5`
   and switches from the demo color-analysis heuristic to real CNN
   predictions** — no code changes needed.

If your dataset's folder names use a different separator style than
`Crop___Disease` (e.g. `Crop_Disease` or `Crop-Disease`), that's fine — the
app normalizes names automatically when matching the prevention/treatment
knowledge base and the crop dropdown.

Alternative: `ml/train_disease_model.py` runs the identical training locally
if you'd rather not use Colab, given a GPU (or patience on CPU):
```bash
pip install tensorflow
python ml/train_disease_model.py --data /path/to/your/dataset --epochs 15
```


---

## 4. Retraining the yield model

```bash
python ml/train_yield_model.py
```

---

## 5. Project structure

```
smart-farming-system/
├── app.py                     # Flask app (routes, auth, APIs)
├── db.py                      # SQLite: users + prediction history
├── requirements.txt
├── data/
│   ├── crop_yield.csv         # real historical dataset
│   └── app.db                 # auto-created on first run (users/history)
├── ml/
│   ├── dataset/                # <- put your 54,000 images here (see Section 3)
│   ├── train_yield_model.py
│   ├── yield_model.pkl
│   ├── yield_meta.json
│   ├── train_disease_model.py
│   ├── disease_model.h5        # <- appears after you train (Section 3)
│   ├── disease_utils.py
│   ├── disease_classes.json
│   └── disease_info.json
├── templates/
│   ├── base.html, index.html, yield.html
│   ├── login.html, register.html, history.html
└── static/
    ├── css/style.css
    ├── js/disease.js, js/yield.js
    └── uploads/
```
