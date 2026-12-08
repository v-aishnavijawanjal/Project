"""
app.py
------
Flask backend for Krishi Mitra (कृषि मित्र) - AI-Based Smart Farming System.

Routes:
    GET  /                     -> Disease Detection page
    GET  /yield                 -> Crop Yield Prediction page
    POST /api/predict-disease   -> multipart image upload -> disease + prevention JSON
    POST /api/predict-yield     -> form data -> predicted yield JSON

    GET/POST /register          -> farmer sign up (name, phone, password)
    GET/POST /login             -> farmer login
    GET      /logout            -> logout
    GET      /history           -> logged-in farmer's past disease/yield checks

Login is completely OPTIONAL - anyone can use disease detection and yield
prediction without an account. Logging in only additionally saves each
result to that farmer's personal history. Auth uses Flask's built-in
signed session cookies (no extra login library needed).

Run:
    pip install -r requirements.txt
    python app.py
Then open http://127.0.0.1:5000
"""

import functools
import json
import os
import uuid

import joblib
import pandas as pd
from flask import (
    Flask, flash, g, jsonify, redirect, render_template, request,
    session, url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

import db
from ml.disease_utils import predict_disease

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_CONTENT_LENGTH = 5 * 1024 * 1024  # 5 MB, matches the UI copy

YIELD_MODEL_PATH = os.path.join(BASE_DIR, "ml", "yield_model.pkl")
YIELD_META_PATH = os.path.join(BASE_DIR, "ml", "yield_meta.json")

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
# NOTE: for a real deployment, set this via an environment variable instead.
app.config["SECRET_KEY"] = os.environ.get("KRISHI_MITRA_SECRET", "dev-secret-change-me")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

db.init_db()

# ---- Load the trained yield model + metadata once at startup ----
yield_model = joblib.load(YIELD_MODEL_PATH)
with open(YIELD_META_PATH) as f:
    yield_meta = json.load(f)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ==================== Simple session-based auth ====================

@app.before_request
def load_logged_in_farmer():
    user_id = session.get("user_id")
    g.user = db.get_user_by_id(user_id) if user_id else None


@app.context_processor
def inject_current_user():
    # Makes `current_user` available in every template, mimicking the
    # Flask-Login API (current_user.is_authenticated / .name) without
    # requiring that extra dependency.
    class _CurrentUser:
        is_authenticated = g.user is not None
        name = g.user["name"] if g.user else None
        id = g.user["id"] if g.user else None
    return {"current_user": _CurrentUser()}


def login_required(view):
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if g.user is None:
            flash("Please log in to view that page.")
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


# ==================== Pages ====================

def _crop_prefix(class_name):
    """Extract the crop name from a class folder name, tolerant of the
    different separator styles used by different PlantVillage downloads
    (Tomato___Early_blight, Tomato_Early_blight, Tomato-Early_blight ...)."""
    for sep in ("___", "__", "-"):
        if sep in class_name:
            return class_name.split(sep)[0].replace("_", " ").strip()
    return class_name.split("_")[0].strip()


@app.route("/")
def index():
    crops = sorted({_crop_prefix(c) for c in
                     json.load(open(os.path.join(BASE_DIR, "ml", "disease_classes.json")))})
    return render_template("index.html", crops=crops, active="home")


@app.route("/yield")
def yield_page():
    return render_template(
        "yield.html",
        crops=yield_meta["crops"],
        seasons=yield_meta["seasons"],
        states=yield_meta["states"],
        ranges=yield_meta["ranges"],
        active="yield",
    )


@app.route("/history")
@login_required
def history_page():
    entries = db.get_history_for_user(g.user["id"])
    return render_template("history.html", entries=entries, active="history")


# ==================== Auth ====================

@app.route("/register", methods=["GET", "POST"])
def register():
    if g.user:
        return redirect(url_for("index"))

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        phone = request.form.get("phone", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm", "")

        if not name or not phone or not password:
            flash("Please fill in all fields.")
        elif len(phone) < 6:
            flash("Please enter a valid phone number.")
        elif password != confirm:
            flash("Passwords do not match.")
        elif len(password) < 4:
            flash("Password should be at least 4 characters.")
        elif db.get_user_by_phone(phone):
            flash("An account with this phone number already exists. Please log in.")
        else:
            user_id = db.create_user(name, phone, generate_password_hash(password))
            if user_id:
                session.clear()
                session["user_id"] = user_id
                return redirect(url_for("index"))
            flash("Could not create account. Please try again.")

    return render_template("register.html", active="register")


@app.route("/login", methods=["GET", "POST"])
def login():
    if g.user:
        return redirect(url_for("index"))

    if request.method == "POST":
        phone = request.form.get("phone", "").strip()
        password = request.form.get("password", "")
        row = db.get_user_by_phone(phone)
        if row and check_password_hash(row["password_hash"], password):
            session.clear()
            session["user_id"] = row["id"]
            next_url = request.args.get("next") or url_for("index")
            return redirect(next_url)
        flash("Invalid phone number or password.")

    return render_template("login.html", active="login")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))


# ==================== APIs ====================

@app.route("/api/predict-disease", methods=["POST"])
def api_predict_disease():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    selected_crop = request.form.get("crop", "").strip() or None

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type. Use JPG, JPEG or PNG."}), 400

    filename = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    try:
        result = predict_disease(save_path, selected_crop=selected_crop)
    except Exception as exc:  # keep the demo resilient
        return jsonify({"error": f"Prediction failed: {exc}"}), 500

    result["image_url"] = f"/static/uploads/{filename}"

    # Save to history only if the farmer is logged in - never required.
    if g.user:
        summary = f"{result['crop']} - {result['disease']} ({result['confidence']}%)"
        db.add_history(g.user["id"], "disease", summary, result)
        result["saved_to_history"] = True
    else:
        result["saved_to_history"] = False

    return jsonify(result)


@app.route("/api/predict-yield", methods=["POST"])
def api_predict_yield():
    data = request.get_json(silent=True) or request.form
    required = ["crop", "season", "state", "area", "rainfall", "fertilizer", "pesticide"]
    missing = [k for k in required if k not in data or str(data[k]).strip() == ""]
    if missing:
        return jsonify({"error": f"Missing fields: {', '.join(missing)}"}), 400

    try:
        row = pd.DataFrame([{
            "Crop": str(data["crop"]).strip(),
            "Season": str(data["season"]).strip(),
            "State": str(data["state"]).strip(),
            "Area": float(data["area"]),
            "Annual_Rainfall": float(data["rainfall"]),
            "Fertilizer": float(data["fertilizer"]),
            "Pesticide": float(data["pesticide"]),
        }])
        predicted_yield = float(yield_model.predict(row)[0])
        predicted_yield = max(predicted_yield, 0.0)
        estimated_production = predicted_yield * float(data["area"])
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500

    result = {
        "predicted_yield": round(predicted_yield, 3),
        "unit": "tonnes / hectare",
        "estimated_total_production": round(estimated_production, 2),
        "inputs": {
            "crop": data["crop"], "season": data["season"], "state": data["state"],
            "area": data["area"], "rainfall": data["rainfall"],
            "fertilizer": data["fertilizer"], "pesticide": data["pesticide"],
        },
    }

    if g.user:
        summary = f"{data['crop']} in {data['state']} - {result['predicted_yield']} t/ha"
        db.add_history(g.user["id"], "yield", summary, result)
        result["saved_to_history"] = True
    else:
        result["saved_to_history"] = False

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
