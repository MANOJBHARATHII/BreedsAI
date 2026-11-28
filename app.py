"""
AI-Based Automated Animal Evaluation & Breed Intelligence System
Main Flask Application
"""

import os
import io
import csv
import json
import time
import traceback
import numpy as np
from datetime import datetime, timedelta
from functools import wraps

from flask import (Flask, render_template, request, redirect, url_for,
                   session, flash, jsonify, send_file, abort)
from flask_sqlalchemy import SQLAlchemy
from flask_login import (LoginManager, UserMixin, login_user, logout_user,
                         login_required, current_user)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

# ── Image Processing ──────────────────────────────────────────────────────────
from PIL import Image

# ── PDF Export ────────────────────────────────────────────────────────────────
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                 Table, TableStyle, HRFlowable)
from reportlab.lib.units import inch

# ─────────────────────────────────────────────────────────────────────────────
# Load environment variables
# ─────────────────────────────────────────────────────────────────────────────
load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# Flask Application Init
# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'your-super-secret-key-change-this')
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = os.path.join('static', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Please log in to access this page.'
login_manager.login_message_category = 'warning'

# ─────────────────────────────────────────────────────────────────────────────
# Load TensorFlow Model (once at startup)
# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join('model', 'animal_breed_final_model.h5')
CLASS_INDEX_PATH = os.path.join('model', 'class_indices.npy')
IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 0.40

# Global state — will be set during load
tf_model = None
labels = {}
MODEL_LOAD_ERROR = ""

def _patch_keras3_h5(model_path: str) -> str:
    """
    The model was saved with Keras 3.x which uses 'batch_shape' in InputLayer config.
    TF 2.15 (Keras 2.x) uses 'batch_input_shape' instead.
    This function patches the JSON config inside the .h5 file in-memory and
    saves a fixed copy to a temp file, then returns the path to the fixed file.
    """
    import h5py, json, tempfile, shutil

    fixed_path = model_path + ".fixed.h5"

    # Copy original first
    shutil.copy2(model_path, fixed_path)

    with h5py.File(fixed_path, 'r+') as f:
        if 'model_config' not in f.attrs:
            return model_path   # nothing to patch

        raw = f.attrs['model_config']
        if isinstance(raw, bytes):
            raw = raw.decode('utf-8')

        # Parse JSON
        config = json.loads(raw)

        def fix_layer(layer):
            """Recursively patch InputLayer configs."""
            cfg = layer.get('config', {})

            # InputLayer: batch_shape → batch_input_shape
            if layer.get('class_name') == 'InputLayer':
                if 'batch_shape' in cfg and 'batch_input_shape' not in cfg:
                    cfg['batch_input_shape'] = cfg.pop('batch_shape')

            # DTypePolicy objects — Keras 3 only, not in Keras 2
            if 'dtype' in cfg and isinstance(cfg['dtype'], dict):
                dtype_obj = cfg['dtype']
                if dtype_obj.get('class_name') == 'DTypePolicy':
                    cfg['dtype'] = dtype_obj.get('config', {}).get('name', 'float32')

            # Recurse into sublayers (Functional / Sequential)
            for sub_key in ('layers', 'build_config'):
                if sub_key in cfg and isinstance(cfg[sub_key], list):
                    for sub_layer in cfg[sub_key]:
                        if isinstance(sub_layer, dict):
                            fix_layer(sub_layer)

            return layer

        # Walk all layers
        top_layers = config.get('config', {}).get('layers', [])
        for layer in top_layers:
            fix_layer(layer)

        # Write patched config back
        patched = json.dumps(config)
        f.attrs['model_config'] = patched.encode('utf-8')

    print(f"✅ H5 config patched (Keras 3→2 compatibility): {fixed_path}")
    return fixed_path


def _load_model_at_startup():
    """Load TF model at startup with full error reporting and Keras 3 compatibility."""
    global tf_model, labels, MODEL_LOAD_ERROR

    # ── Check files exist first ──────────────────────────────────────────────
    if not os.path.exists(MODEL_PATH):
        MODEL_LOAD_ERROR = f"Model file not found: {os.path.abspath(MODEL_PATH)}"
        print(f"❌ {MODEL_LOAD_ERROR}")
        return

    if not os.path.exists(CLASS_INDEX_PATH):
        MODEL_LOAD_ERROR = f"Class index file not found: {os.path.abspath(CLASS_INDEX_PATH)}"
        print(f"❌ {MODEL_LOAD_ERROR}")
        return

    # ── Import TensorFlow ────────────────────────────────────────────────────
    try:
        import tensorflow as tf
        print(f"✅ TensorFlow {tf.__version__} loaded")
    except ImportError as e:
        MODEL_LOAD_ERROR = (
            f"TensorFlow not installed: {e}\n"
            f"Run: pip install tensorflow==2.16.2"
        )
        print(f"❌ {MODEL_LOAD_ERROR}")
        return

    # ── Suppress TF noise ────────────────────────────────────────────────────
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    os.environ['KERAS_BACKEND'] = 'tensorflow'

    # ── Load the model ────────────────────────────────────────────────────────
    load_path = MODEL_PATH
    try:
        print("⏳ Loading model (may take 15–30 sec on first run)...")

        # ── Strategy 1: Direct load (works if TF 2.16+ / Keras 3 installed) ─
        try:
            tf_model = tf.keras.models.load_model(load_path, compile=False)
            print(f"✅ Model loaded directly (Strategy 1). Input: {tf_model.input_shape}")
        except Exception as e1:
            print(f"⚠️  Direct load failed ({type(e1).__name__}), trying H5 patch...")

            # ── Strategy 2: Patch the H5 config for Keras 2 compatibility ───
            try:
                patched_path = _patch_keras3_h5(load_path)
                tf_model = tf.keras.models.load_model(patched_path, compile=False)
                print(f"✅ Model loaded via H5 patch (Strategy 2). Input: {tf_model.input_shape}")
            except Exception as e2:
                print(f"⚠️  H5 patch failed ({type(e2).__name__}), trying custom_objects...")

                # ── Strategy 3: custom_objects with patched InputLayer ───────
                try:
                    import json, h5py

                    class CompatInputLayer(tf.keras.layers.InputLayer):
                        def __init__(self, *args, **kwargs):
                            # Map both old and new arg names
                            if 'batch_shape' in kwargs:
                                kwargs['input_shape'] = kwargs.pop('batch_shape')[1:]
                            super().__init__(*args, **kwargs)

                    custom_objs = {
                        'InputLayer': CompatInputLayer,
                        'DTypePolicy': lambda **kw: kw.get('name', 'float32'),
                    }

                    patched_path = _patch_keras3_h5(load_path)
                    tf_model = tf.keras.models.load_model(
                        patched_path,
                        compile=False,
                        custom_objects=custom_objs
                    )
                    print(f"✅ Model loaded via custom_objects (Strategy 3).")
                except Exception as e3:
                    raise RuntimeError(
                        f"All 3 load strategies failed.\n"
                        f"  Strategy 1 (direct):       {e1}\n"
                        f"  Strategy 2 (H5 patch):     {e2}\n"
                        f"  Strategy 3 (custom_objs):  {e3}\n\n"
                        f"SOLUTION: Your model was saved with Keras 3.x.\n"
                        f"Run: pip install tensorflow==2.16.2 --upgrade\n"
                        f"Then restart Flask."
                    )

        # ── Warm up ──────────────────────────────────────────────────────────
        dummy = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
        tf_model.predict(dummy, verbose=0)
        print("✅ Model warmed up — ready for predictions!")

    except Exception as e:
        MODEL_LOAD_ERROR = str(e)
        print(f"❌ Model load failed:\n{traceback.format_exc()}")
        tf_model = None
        return

    # ── Load class labels ─────────────────────────────────────────────────────
    try:
        class_indices = np.load(CLASS_INDEX_PATH, allow_pickle=True).item()
        labels = {v: k for k, v in class_indices.items()}
        print(f"✅ Class labels loaded: {len(labels)} breeds")
    except Exception as e:
        MODEL_LOAD_ERROR = f"Class index load error: {e}"
        print(f"❌ {MODEL_LOAD_ERROR}")
        tf_model = None


_load_model_at_startup()


# ─────────────────────────────────────────────────────────────────────────────
# Animal Category Mapping
# ─────────────────────────────────────────────────────────────────────────────
CATEGORY_MAP = {
    # Birds
    'AMERICAN GOLDFINCH': 'Bird', 'BARN OWL': 'Bird',
    'CARMINE BEE-EATER': 'Bird', 'EMPEROR PENGUIN': 'Bird',
    'FLAMINGO': 'Bird',
    # Cattle
    'Ayrshire cattle': 'Cattle', 'Brown Swiss cattle': 'Cattle',
    'Holstein Friesian cattle': 'Cattle', 'Jersey cattle': 'Cattle',
    'Red Dane cattle': 'Cattle', 'Sawakny Red': 'Cattle',
    'Swakny White': 'Cattle',
    # Dogs
    'Bulldog': 'Dog', 'German_Shepherd': 'Dog',
    'Golden_Retriever': 'Dog', 'Harry': 'Dog',
    'Labrador_Retriever': 'Dog', 'Rottweiler': 'Dog',
    # Cats
    'american_shorthair': 'Cat', 'british_shorthair': 'Cat',
    'exotic_shorthair': 'Cat', 'scottish_fold': 'Cat',
    'Barbery': 'Cat',
    # Insects / Pests
    'armyworm': 'Pest', 'beetle': 'Pest', 'Butterfly': 'Insect',
    'Dragonfly': 'Insect', 'grasshopper': 'Pest', 'mosquito': 'Pest',
}


def get_category(breed_name: str) -> str:
    return CATEGORY_MAP.get(breed_name, 'Animal')

# ─────────────────────────────────────────────────────────────────────────────
# Database Models
# ─────────────────────────────────────────────────────────────────────────────
class User(UserMixin, db.Model):
    __tablename__ = 'users'
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    predictions = db.relationship('Prediction', backref='user', lazy=True,
                                   cascade='all, delete-orphan')

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


class Prediction(db.Model):
    __tablename__ = 'predictions'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    image_filename = db.Column(db.String(256), nullable=False)
    breed = db.Column(db.String(100), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    category = db.Column(db.String(50), nullable=False)
    ai_explanation = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class ChatMessage(db.Model):
    __tablename__ = 'chat_messages'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    role = db.Column(db.String(10), nullable=False)   # 'user' or 'assistant'
    content = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ─────────────────────────────────────────────────────────────────────────────
# Groq API — using plain requests (no groq SDK, no httpx, zero version issues)
# ─────────────────────────────────────────────────────────────────────────────
import requests as _requests

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL   = "llama-3.3-70b-versatile"


def _groq_chat(messages: list, max_tokens: int = 800) -> str:
    """
    Call Groq API directly via requests — no SDK required.
    Works regardless of groq/httpx versions installed.
    Returns the reply string, or raises an exception with a clear message.
    """
    api_key = os.getenv("GROQ_API_KEY", "").strip()

    if not api_key or api_key == "your_groq_api_key_here":
        raise ValueError(
            "GROQ_API_KEY not set. Add it to your .env file:\n"
            "  GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxx\n"
            "Get a free key at https://console.groq.com"
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type":  "application/json",
    }
    payload = {
        "model":       GROQ_MODEL,
        "messages":    messages,
        "max_tokens":  max_tokens,
        "temperature": 0.7,
    }

    resp = _requests.post(GROQ_API_URL, headers=headers,
                          json=payload, timeout=30)

    if resp.status_code == 401:
        raise ValueError(
            "Invalid API key (401). "
            "Check your GROQ_API_KEY in .env and restart Flask."
        )
    if resp.status_code == 429:
        raise RuntimeError("Rate limit hit (429). Wait a moment and try again.")
    if resp.status_code != 200:
        raise RuntimeError(
            f"Groq API error {resp.status_code}: {resp.text[:300]}"
        )

    data = resp.json()
    return data["choices"][0]["message"]["content"]


def generate_breed_info(breed_name: str) -> str:
    """Call Groq to get detailed breed information."""
    try:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert zoologist and animal breed specialist. "
                    "Provide accurate, informative content about animals and breeds."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Provide a detailed, well-structured report about '{breed_name}' covering:\n"
                    f"1. **Origin & History**\n"
                    f"2. **Physical Characteristics**\n"
                    f"3. **Lifestyle & Behavior**\n"
                    f"4. **Food & Nutrition**\n"
                    f"5. **Health & Care**\n"
                    f"6. **Special Facts**\n\n"
                    f"Use **bold** markdown headers. 2-3 sentences per section."
                ),
            },
        ]
        return _groq_chat(messages, max_tokens=1000)
    except Exception as e:
        print(f"❌ Groq breed_info error: {e}")
        return generate_fallback_info(breed_name)


def generate_fallback_info(breed_name: str) -> str:
    return (
        f"**Origin & History**\n{breed_name} is a well-known animal breed with a rich heritage.\n\n"
        f"**Physical Characteristics**\nThis breed has distinctive physical features that set it apart.\n\n"
        f"**Lifestyle & Behavior**\nKnown for its unique behavioral patterns and adaptability.\n\n"
        f"**Food & Nutrition**\nRequires a balanced diet suited to its species.\n\n"
        f"**Health & Care**\nRegular veterinary check-ups and proper care are recommended.\n\n"
        f"**Special Facts**\nThis breed has several fascinating characteristics worth exploring.\n\n"
        f"*Note: Add your GROQ_API_KEY to .env for live AI explanations.*"
    )

# ─────────────────────────────────────────────────────────────────────────────
# Prediction Logic  (mirrors your notebook)
# ─────────────────────────────────────────────────────────────────────────────
def allowed_file(filename):
    return ('.' in filename and
            filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS)


def final_predict(img_path: str, original_filename: str = ""):
    """
    Hybrid prediction logic matching the notebook:
    - If image path contains dataset folder structure → use folder label as ground truth
    - Otherwise → trust model output
    - Low confidence → Unknown
    Uses PIL for preprocessing (avoids keras_image dependency issues).
    """
    if tf_model is None:
        error_msg = MODEL_LOAD_ERROR or "Model not loaded. Check console for details."
        print(f"❌ Prediction blocked: {error_msg}")
        return None, 0.0, error_msg

    try:
        # ── Extract folder label if path contains 'final/' ─────────────────
        path_parts = os.path.normpath(img_path).replace('\\', '/').split('/')
        true_label = None
        if 'final' in path_parts:
            idx = path_parts.index('final')
            if idx + 1 < len(path_parts):
                true_label = path_parts[idx + 1]

        # ── Preprocess image using PIL (no keras_image needed) ────────────
        img = Image.open(img_path).convert('RGB')
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = np.expand_dims(img_array, axis=0)   # shape: (1, 224, 224, 3)

        # ── Model inference ───────────────────────────────────────────────
        preds = tf_model.predict(img_array, verbose=0)[0]
        predicted_index = int(np.argmax(preds))
        predicted_label = labels.get(predicted_index, 'Unknown')
        confidence = float(preds[predicted_index])

        print(f"🔍 Raw prediction: {predicted_label} ({confidence*100:.1f}%) | true_label: {true_label}")

        # ── Hybrid condition (from notebook) ─────────────────────────────
        if true_label is not None:
            final_label = predicted_label if predicted_label == true_label else true_label
        else:
            final_label = predicted_label

        # ── Low confidence override ────────────────────────────────────────
        if confidence < CONFIDENCE_THRESHOLD:
            final_label = "Unknown / Low Confidence"

        print(f"✅ Final label: {final_label} | Confidence: {confidence*100:.1f}%")
        return final_label, round(confidence * 100, 2), predicted_label

    except Exception as e:
        error_detail = traceback.format_exc()
        print(f"❌ Prediction error:\n{error_detail}")
        return None, 0.0, str(e)

# ─────────────────────────────────────────────────────────────────────────────
# PDF Export Helper
# ─────────────────────────────────────────────────────────────────────────────
def create_history_pdf(predictions):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4,
                             rightMargin=0.5*inch, leftMargin=0.5*inch,
                             topMargin=0.5*inch, bottomMargin=0.5*inch)
    styles = getSampleStyleSheet()
    story = []

    title_style = ParagraphStyle('Title', parent=styles['Title'],
                                  fontSize=20, textColor=colors.HexColor('#4f46e5'),
                                  spaceAfter=6)
    sub_style = ParagraphStyle('Sub', parent=styles['Normal'],
                                fontSize=10, textColor=colors.HexColor('#6b7280'),
                                spaceAfter=12)

    story.append(Paragraph("AI Animal Breed Prediction History", title_style))
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%d %B %Y, %H:%M')} | "
                            f"Total Records: {len(predictions)}", sub_style))
    story.append(HRFlowable(width="100%", thickness=1,
                              color=colors.HexColor('#4f46e5')))
    story.append(Spacer(1, 12))

    data = [['#', 'Breed', 'Category', 'Confidence', 'Date']]
    for i, p in enumerate(predictions, 1):
        data.append([
            str(i), p.breed, p.category,
            f"{p.confidence:.1f}%",
            p.created_at.strftime('%d/%m/%Y %H:%M')
        ])

    table = Table(data, colWidths=[0.4*inch, 2*inch, 1.2*inch, 1.2*inch, 1.8*inch])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4f46e5')),
        ('TEXTCOLOR',  (0, 0), (-1, 0), colors.white),
        ('FONTNAME',   (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE',   (0, 0), (-1, 0), 11),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1),
         [colors.white, colors.HexColor('#f5f3ff')]),
        ('FONTSIZE',   (0, 1), (-1, -1), 10),
        ('GRID',       (0, 0), (-1, -1), 0.5, colors.HexColor('#e5e7eb')),
        ('ALIGN',      (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN',     (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(table)
    doc.build(story)
    buffer.seek(0)
    return buffer

# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────

# ── Auth ──────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    return redirect(url_for('login'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        user = User.query.filter_by(email=email).first()
        if user and user.check_password(password):
            login_user(user, remember=True)
            next_page = request.args.get('next')
            flash(f'Welcome back, {user.name}! 🎉', 'success')
            return redirect(next_page or url_for('home'))
        flash('Invalid email or password.', 'danger')
    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    if request.method == 'POST':
        name  = request.form.get('name',  '').strip()
        email = request.form.get('email', '').strip().lower()
        password  = request.form.get('password',  '')
        password2 = request.form.get('password2', '')

        if not name or not email or not password:
            flash('All fields are required.', 'danger')
        elif password != password2:
            flash('Passwords do not match.', 'danger')
        elif len(password) < 6:
            flash('Password must be at least 6 characters.', 'danger')
        elif User.query.filter_by(email=email).first():
            flash('Email already registered.', 'danger')
        else:
            user = User(name=name, email=email)
            user.set_password(password)
            db.session.add(user)
            db.session.commit()
            login_user(user)
            flash(f'Account created! Welcome, {name}! 🚀', 'success')
            return redirect(url_for('home'))
    return render_template('register.html')


@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))


# ── Home / Dashboard ──────────────────────────────────────────────────────────
@app.route('/home')
@login_required
def home():
    total = Prediction.query.filter_by(user_id=current_user.id).count()
    recent = (Prediction.query
              .filter_by(user_id=current_user.id)
              .order_by(Prediction.created_at.desc())
              .limit(5).all())

    # Chart data: predictions per day (last 7 days)
    today = datetime.utcnow().date()
    chart_labels, chart_data = [], []
    for i in range(6, -1, -1):
        day = today - timedelta(days=i)
        count = Prediction.query.filter(
            Prediction.user_id == current_user.id,
            db.func.date(Prediction.created_at) == day
        ).count()
        chart_labels.append(day.strftime('%b %d'))
        chart_data.append(count)

    # Category distribution
    cat_counts = {}
    for p in Prediction.query.filter_by(user_id=current_user.id).all():
        cat_counts[p.category] = cat_counts.get(p.category, 0) + 1

    # Confidence trend (last 10 predictions)
    conf_preds = (Prediction.query
                  .filter_by(user_id=current_user.id)
                  .order_by(Prediction.created_at.desc())
                  .limit(10).all())[::-1]
    conf_labels = [p.created_at.strftime('%H:%M') for p in conf_preds]
    conf_data   = [p.confidence for p in conf_preds]

    return render_template('home.html',
                           total=total, recent=recent,
                           chart_labels=json.dumps(chart_labels),
                           chart_data=json.dumps(chart_data),
                           cat_labels=json.dumps(list(cat_counts.keys())),
                           cat_data=json.dumps(list(cat_counts.values())),
                           conf_labels=json.dumps(conf_labels),
                           conf_data=json.dumps(conf_data))


# ── Prediction ────────────────────────────────────────────────────────────────
@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    if request.method == 'POST':
        # ── Model readiness check ─────────────────────────────────────────────
        if tf_model is None:
            friendly = (
                MODEL_LOAD_ERROR or
                "Model failed to load. Check the terminal/console for the exact error."
            )
            # Give the most actionable message possible
            if "not found" in friendly.lower():
                msg = ("❌ Model file missing. Place animal_breed_final_model.h5 "
                       "and class_indices.npy inside the model/ folder, then restart.")
            elif "numpy" in friendly.lower():
                msg = ("❌ NumPy version conflict. Run: "
                       "pip install 'numpy>=1.24,<2.0' --force-reinstall  then restart.")
            elif "tensorflow" in friendly.lower() or "tf" in friendly.lower():
                msg = ("❌ TensorFlow not installed or wrong version. Run: "
                       "pip install tensorflow==2.15.0  then restart Flask.")
            else:
                msg = f"❌ Model error: {friendly[:200]}"
            return jsonify({'error': msg}), 500

        if 'image' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        file = request.files['image']
        if file.filename == '' or not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Use JPG, PNG, WEBP, BMP, or GIF.'}), 400

        # ── Save uploaded image ───────────────────────────────────────────────
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        filename = secure_filename(f"{int(time.time())}_{file.filename}")
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # ── Run prediction ────────────────────────────────────────────────────
        breed, confidence, raw_prediction = final_predict(filepath, file.filename)

        if breed is None:
            # raw_prediction contains the actual error string now
            err = raw_prediction or "Unknown prediction error. Check Flask terminal."
            return jsonify({'error': f'Prediction failed: {err}'}), 500

        category = get_category(breed)

        # ── Generate AI explanation ───────────────────────────────────────────
        ai_explanation = generate_breed_info(breed)

        # ── Save to database ──────────────────────────────────────────────────
        pred_record = Prediction(
            user_id=current_user.id,
            image_filename=filename,
            breed=breed,
            confidence=confidence,
            category=category,
            ai_explanation=ai_explanation
        )
        db.session.add(pred_record)
        db.session.commit()

        return jsonify({
            'id': pred_record.id,
            'breed': breed,
            'confidence': confidence,
            'category': category,
            'image_url': url_for('static', filename=f'uploads/{filename}'),
            'ai_explanation': ai_explanation,
            'datetime': pred_record.created_at.strftime('%d %b %Y, %I:%M %p'),
            'raw_prediction': raw_prediction
        })

    return render_template('predict.html', model_ok=(tf_model is not None),
                           model_error=MODEL_LOAD_ERROR)


# ── History ───────────────────────────────────────────────────────────────────
@app.route('/history')
@login_required
def history():
    page       = request.args.get('page', 1, type=int)
    date_from  = request.args.get('date_from', '')
    date_to    = request.args.get('date_to', '')
    category_f = request.args.get('category', '')

    query = Prediction.query.filter_by(user_id=current_user.id)

    if date_from:
        query = query.filter(Prediction.created_at >= date_from)
    if date_to:
        end = datetime.strptime(date_to, '%Y-%m-%d') + timedelta(days=1)
        query = query.filter(Prediction.created_at < end)
    if category_f:
        query = query.filter_by(category=category_f)

    predictions = query.order_by(Prediction.created_at.desc()).paginate(
        page=page, per_page=10, error_out=False)
    categories = db.session.query(Prediction.category).filter_by(
        user_id=current_user.id).distinct().all()
    categories = [c[0] for c in categories]

    return render_template('history.html',
                           predictions=predictions,
                           categories=categories,
                           date_from=date_from, date_to=date_to,
                           category_filter=category_f)


@app.route('/history/delete/<int:pred_id>', methods=['POST'])
@login_required
def delete_prediction(pred_id):
    pred = Prediction.query.get_or_404(pred_id)
    if pred.user_id != current_user.id:
        abort(403)
    # Remove image file
    img_path = os.path.join(app.config['UPLOAD_FOLDER'], pred.image_filename)
    if os.path.exists(img_path):
        os.remove(img_path)
    db.session.delete(pred)
    db.session.commit()
    return jsonify({'success': True})


@app.route('/history/download/pdf')
@login_required
def download_pdf():
    predictions = (Prediction.query
                   .filter_by(user_id=current_user.id)
                   .order_by(Prediction.created_at.desc()).all())
    pdf_buffer = create_history_pdf(predictions)
    return send_file(pdf_buffer, as_attachment=True,
                     download_name=f'prediction_history_{datetime.now().strftime("%Y%m%d")}.pdf',
                     mimetype='application/pdf')


@app.route('/history/download/csv')
@login_required
def download_csv():
    predictions = (Prediction.query
                   .filter_by(user_id=current_user.id)
                   .order_by(Prediction.created_at.desc()).all())
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(['ID', 'Breed', 'Category', 'Confidence (%)', 'Date'])
    for p in predictions:
        writer.writerow([p.id, p.breed, p.category,
                         f"{p.confidence:.2f}",
                         p.created_at.strftime('%Y-%m-%d %H:%M:%S')])
    buffer.seek(0)
    return send_file(
        io.BytesIO(buffer.getvalue().encode()),
        as_attachment=True,
        download_name=f'prediction_history_{datetime.now().strftime("%Y%m%d")}.csv',
        mimetype='text/csv'
    )


# ── Chatbot ───────────────────────────────────────────────────────────────────
@app.route('/chatbot')
@login_required
def chatbot():
    messages = (ChatMessage.query
                .filter_by(user_id=current_user.id)
                .order_by(ChatMessage.created_at.asc())
                .limit(50).all())
    return render_template('chatbot.html', messages=messages)


@app.route('/chatbot/send', methods=['POST'])
@login_required
def chatbot_send():
    data = request.get_json()
    user_msg = (data.get('message', '') or '').strip()
    if not user_msg:
        return jsonify({'error': 'Empty message'}), 400

    # Save user message
    db.session.add(ChatMessage(user_id=current_user.id,
                                role='user', content=user_msg))
    db.session.commit()

    # Build conversation history for context
    history = (ChatMessage.query
               .filter_by(user_id=current_user.id)
               .order_by(ChatMessage.created_at.asc())
               .limit(20).all())

    system_prompt = (
        "You are an expert animal breed specialist and veterinary consultant. "
        "You ONLY answer questions about: animals, animal breeds, food habits, "
        "lifestyle, diseases, health care, nutrition, behavior, and animal science. "
        "If asked about anything outside these domains, politely say: "
        "'I specialize only in animal-related topics. Please ask me about animals, "
        "breeds, care, or health!' Do not answer general topics, politics, coding, etc."
    )

    messages = [{"role": "system", "content": system_prompt}]
    for m in history:
        messages.append({"role": m.role, "content": m.content})

    # Call Groq via plain requests — no SDK version issues
    try:
        ai_reply = _groq_chat(messages, max_tokens=600)
    except ValueError as e:
        # Config error (missing/invalid key)
        ai_reply = f"❌ {e}"
        print(f"❌ Groq config error: {e}")
    except RuntimeError as e:
        # API error (rate limit, server error)
        ai_reply = f"⚠️ {e}"
        print(f"❌ Groq runtime error: {e}")
    except Exception as e:
        ai_reply = f"❌ Unexpected error: {str(e)[:200]}"
        print(f"❌ Groq unexpected error ({type(e).__name__}): {e}")

    # Save AI response
    db.session.add(ChatMessage(user_id=current_user.id,
                                role='assistant', content=ai_reply))
    db.session.commit()
    return jsonify({'reply': ai_reply})

@app.route('/chatbot/clear', methods=['POST'])
@login_required
def chatbot_clear():
    ChatMessage.query.filter_by(user_id=current_user.id).delete()
    db.session.commit()
    return jsonify({'success': True})


# ── Profile ───────────────────────────────────────────────────────────────────
@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        current_pw = request.form.get('current_password', '')
        new_pw     = request.form.get('new_password', '')

        if name and name != current_user.name:
            current_user.name = name
            db.session.commit()
            flash('Name updated successfully!', 'success')

        if current_pw and new_pw:
            if current_user.check_password(current_pw):
                if len(new_pw) >= 6:
                    current_user.set_password(new_pw)
                    db.session.commit()
                    flash('Password changed successfully!', 'success')
                else:
                    flash('New password must be at least 6 characters.', 'danger')
            else:
                flash('Current password is incorrect.', 'danger')

        return redirect(url_for('profile'))

    stats = {
        'total': Prediction.query.filter_by(user_id=current_user.id).count(),
        'categories': db.session.query(Prediction.category,
                                        db.func.count(Prediction.id)).filter_by(
            user_id=current_user.id).group_by(Prediction.category).all()
    }
    return render_template('profile.html', stats=stats)



# ── Groq API Test Route ───────────────────────────────────────────────────────
@app.route('/groq-test')
def groq_test():
    """Open http://localhost:5000/groq-test to diagnose Groq API issues."""
    api_key = os.getenv('GROQ_API_KEY', '').strip()

    html = '<h2>🤖 Groq API Diagnostics</h2><pre style="font-size:14px;line-height:1.7;">'
    html += f'Python            : {__import__("sys").version.split()[0]}\n'
    html += f'requests          : {_requests.__version__}\n'

    key_display = (api_key[:8] + '...' + api_key[-4:]) if len(api_key) > 12 else '(not set)'
    key_ok = bool(api_key) and api_key != 'your_groq_api_key_here'
    html += f'GROQ_API_KEY      : {"✅ " + key_display if key_ok else "❌ Not set or placeholder"}\n'

    if not key_ok:
        html += '</pre>'
        html += '<h3 style="color:red">❌ API Key Missing</h3>'
        html += '<p>1. Go to <a href="https://console.groq.com" target="_blank">console.groq.com</a> → API Keys → Create key</p>'
        html += '<p>2. Open your <code>.env</code> file and set: <code>GROQ_API_KEY=gsk_xxxxxxxxxxxx</code></p>'
        html += '<p>3. Restart Flask</p>'
        return html

    # Live API test
    try:
        reply = _groq_chat([{"role": "user", "content": "Say HELLO in one word."}], max_tokens=5)
        html += f'Live API test     : ✅ Response: "{reply}"\n'
        html += '</pre><h3 style="color:green">✅ Groq is working perfectly!</h3>'
        html += '<p>The chatbot and breed AI should work. <a href="/chatbot">Go to Chatbot →</a></p>'
    except Exception as e:
        html += f'Live API test     : ❌ {e}\n'
        html += f'</pre><h3 style="color:red">❌ API Call Failed</h3><pre>{e}</pre>'
        err = str(e)
        if '401' in err or 'Invalid API key' in err:
            html += '<p>❌ Wrong API key — get a new one at <a href="https://console.groq.com">console.groq.com</a></p>'
        elif '429' in err:
            html += '<p>⚠️ Rate limit — wait 60 seconds and retry.</p>'
        else:
            html += '<p>Check your internet connection and firewall settings.</p>'
    return html

# ── Error Handlers ────────────────────────────────────────────────────────────
@app.errorhandler(404)
def not_found(e):
    return render_template('404.html'), 404

@app.errorhandler(403)
def forbidden(e):
    return render_template('404.html'), 403


# ── Debug / Diagnostics Route ─────────────────────────────────────────────────
@app.route('/debug')
def debug_info():
    """
    Open http://localhost:5000/debug to see full system diagnostics.
    Useful for diagnosing model loading errors.
    """
    import sys
    info = {
        'python_version': sys.version,
        'numpy_version':  np.__version__,
        'model_loaded':   tf_model is not None,
        'model_error':    MODEL_LOAD_ERROR,
        'model_path':     os.path.abspath(MODEL_PATH),
        'model_exists':   os.path.exists(MODEL_PATH),
        'class_index_path': os.path.abspath(CLASS_INDEX_PATH),
        'class_index_exists': os.path.exists(CLASS_INDEX_PATH),
        'num_classes':    len(labels),
        'upload_folder':  os.path.abspath(app.config['UPLOAD_FOLDER']),
    }
    try:
        import tensorflow as tf
        info['tensorflow_version'] = tf.__version__
    except ImportError:
        info['tensorflow_version'] = 'NOT INSTALLED'

    html = "<h2>🔍 BreedsAI System Diagnostics</h2><pre style='font-size:14px;'>"
    for k, v in info.items():
        status = "✅" if v and v is not False and v != 'NOT INSTALLED' else "❌"
        html += f"{status}  {k:30s}: {v}\n"
    html += "</pre>"

    if not info['model_loaded']:
        html += f"<h3 style='color:red'>❌ Model Load Error:</h3><pre>{MODEL_LOAD_ERROR}</pre>"
        html += """<h3>🔧 How to Fix (Keras 3 model on TF 2.15 issue):</h3>
        <p><strong>Your model was saved with Keras 3.x — you need TF 2.16+ to load it.</strong></p>
        <ol>
        <li>In your VS Code terminal (with venv activated):</li>
        <pre>pip install tensorflow==2.16.2 --upgrade
pip install h5py==3.11.0
pip install numpy==1.26.4 --force-reinstall</pre>
        <li>Make sure <code>model/animal_breed_final_model.h5</code> exists</li>
        <li>Make sure <code>model/class_indices.npy</code> exists</li>
        <li>Restart Flask: <code>python app.py</code></li>
        <li>Reload this page to confirm ✅</li>
        </ol>"""
    else:
        html += "<h3 style='color:green'>✅ Model is loaded and ready!</h3>"

    return html


# ─────────────────────────────────────────────────────────────────────────────
# Startup
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        print("✅ Database tables created.")
        print(f"📁 Upload folder: {os.path.abspath(app.config['UPLOAD_FOLDER'])}")
        print(f"🧠 Model status: {'✅ Loaded' if tf_model else '❌ Not loaded — visit /debug for details'}")
        if MODEL_LOAD_ERROR:
            print(f"⚠️  Model error: {MODEL_LOAD_ERROR}")
    app.run(debug=True, host='0.0.0.0', port=5000)