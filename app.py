import json
import os
import pickle
import sqlite3
import smtplib
import threading
import requests
from dotenv import load_dotenv
from csv import writer
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from io import StringIO
from datetime import datetime
from functools import wraps

import numpy as np
from flask import Flask, Response, flash, g, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash


app = Flask(__name__)
load_dotenv()
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "change-me-healthguardian-secret")
app.config["DATABASE"] = "database.db"


RISK_BANDS = [
    (33, "Low"),
    (66, "Medium"),
    (101, "High"),
]

INPUT_RULES = {
    "age": (1, 110),
    "height": (80, 250),
    "weight": (20, 300),
    "glucose": (30, 400),
    "blood_pressure": (40, 240),
    "cholesterol": (80, 500),
    "heart_rate": (30, 220),
    "physical_activity": (0, 40),
    "sleep_hours": (0, 16),
    "ment_hlth": (0, 30),
    "phys_hlth": (0, 30),
}


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(app.config["DATABASE"])
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(exception=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    db = get_db()
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            payload_json TEXT NOT NULL,
            diabetes_risk REAL NOT NULL,
            diabetes_level TEXT NOT NULL,
            heart_risk REAL NOT NULL,
            heart_level TEXT NOT NULL,
            health_score REAL NOT NULL,
            explanations_json TEXT NOT NULL,
            tips_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
        """
    )
    db.commit()


def login_required(view_func):
    @wraps(view_func)
    def wrapped_view(*args, **kwargs):
        if session.get("user_id") is None:
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    return wrapped_view


def load_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file not found: {path}. Run 'python train_models.py' first."
        )
    with open(path, "rb") as f:
        return pickle.load(f)


def get_risk_level(score):
    for threshold, label in RISK_BANDS:
        if score < threshold:
            return label
    return "High"


def compute_bmi(height_cm, weight_kg):
    height_m = max(height_cm / 100.0, 0.5)
    return round(weight_kg / (height_m**2), 2)


def to_feature_vector(form_data):
    bmi = compute_bmi(form_data["height"], form_data["weight"])
    alcohol_map = {"none": 0.0, "occasional": 1.0, "frequent": 2.0}
    sex = 1.0 if form_data["sex"] == "male" else 0.0
    smoking = 1.0 if form_data["smoking"] == "yes" else 0.0
    alcohol_freq = alcohol_map.get(form_data["alcohol"], 0.0)
    
    glucose = float(form_data["glucose"])
    blood_pressure = float(form_data["blood_pressure"])
    cholesterol = float(form_data["cholesterol"])
    heart_rate = float(form_data["heart_rate"])
    physical_activity = float(form_data["physical_activity"])
    sleep_hours = float(form_data["sleep_hours"])
    age = float(form_data["age"])

    return {
        "age": age,
        "bmi": float(bmi),
        "gender_male": sex,   # fixed: training uses "gender_male" not "sex"
        "glucose": glucose,
        "blood_pressure": blood_pressure,
        "cholesterol": cholesterol,
        "heart_rate": heart_rate,
        "physical_activity": physical_activity,
        "sleep_hours": sleep_hours,
        "smoking": smoking,
        "alcohol_freq": alcohol_freq,
        "stroke": float(form_data.get("stroke", 0)),
        "heart_disease_attack": float(form_data.get("heart_disease_attack", 0)),
        "gen_hlth": float(form_data.get("gen_hlth", 3)),
        "diff_walk": float(form_data.get("diff_walk", 0)),
        "ment_hlth": float(form_data.get("ment_hlth", 0)),
        "phys_hlth": float(form_data.get("phys_hlth", 0)),
        "fruits": float(form_data.get("fruits", 1)),
        "veggies": float(form_data.get("veggies", 1)),
        "any_healthcare": float(form_data.get("any_healthcare", 1)),
        "no_doc_bc_cost": float(form_data.get("no_doc_bc_cost", 0)),
        "income": float(form_data.get("income", 5)),
        "education": float(form_data.get("education", 4)),
        "metabolic_load": (glucose * 0.45) + (bmi * 1.5) + (cholesterol * 0.2),
        "recovery_balance": (sleep_hours * 0.9) + (physical_activity * 0.8),
        "cardio_pressure_index": (blood_pressure * 0.7) + (heart_rate * 0.4) + (age * 0.25),
    }


def explain_prediction(model_bundle, feature_values):
    """Identify which features most influenced the prediction and provide human-readable reasons."""
    importances = model_bundle.get("feature_importances", [])
    features = model_bundle.get("feature_columns", [])
    means = model_bundle.get("feature_means", {})
    stds = model_bundle.get("feature_stds", {})

    if not importances or not features:
        return []

    weighted = []
    for idx, feature in enumerate(features):
        if feature not in feature_values or feature not in means or feature not in stds:
            continue
        
        val = feature_values[feature]
        mean = means[feature]
        std = max(stds[feature], 1e-6)
        
        # Calculate Z-score to see direction and magnitude
        standardized = (val - mean) / std
        # Absolute contribution to the prediction
        contribution = standardized * importances[idx]
        
        weighted.append({
            "feature_raw": feature,
            "contribution": contribution,
            "abs_contribution": abs(contribution)
        })

    # Sort by absolute impact
    weighted.sort(key=lambda x: x["abs_contribution"], reverse=True)
    
    # Map technical names to human-readable explanations
    descriptions = {
        "glucose": "Blood sugar levels",
        "blood_pressure": "Blood pressure",
        "bmi": "Body mass index",
        "age": "Age factor",
        "smoking": "Smoking status",
        "physical_activity": "Activity level",
        "heart_rate": "Resting heart rate",
        "cholesterol": "Cholesterol levels",
        "gen_hlth": "General health perception",
        "metabolic_load": "Metabolic strain index",
        "cardio_pressure_index": "Cardiovascular load",
        "recovery_balance": "Sleep & exercise balance"
    }

    explanations = []
    for item in weighted[:5]:
        feat = item["feature_raw"]
        contrib = item["contribution"]
        
        if abs(contrib) < 0.005: continue
        
        impact = "High" if abs(contrib) > 0.08 else "Medium" if abs(contrib) > 0.03 else "Low"
        
        # Determine if it's a risk factor or a protective factor
        if contrib > 0:
            reason = f"Elevated {descriptions.get(feat, feat.replace('_', ' ').title())}"
            type_label = "risk"
        else:
            reason = f"Optimal {descriptions.get(feat, feat.replace('_', ' ').title())}"
            type_label = "protective"
            impact = "Low" # In UI, Low means healthy/protective impact

        explanations.append({
            "feature": descriptions.get(feat, feat.replace("_", " ").title()),
            "impact": impact,
            "reason": reason,
            "type": type_label
        })

    return explanations


def build_model_vector(model_bundle, feature_values):
    features = model_bundle["feature_columns"]
    means = model_bundle.get("feature_means", {})
    stds = model_bundle.get("feature_stds", {})
    row = []
    for feature in features:
        val = float(feature_values.get(feature, means.get(feature, 0.0)))
        mean = means.get(feature, 0.0)
        std = stds.get(feature, 1.0)
        # Apply the same Z-score standardization used during training
        standardized_val = (val - mean) / max(std, 1e-6)
        row.append(standardized_val)
    return np.array([row], dtype=float)


def _smart_fallback(form_data, result):
    """Generate smart, risk-specific fallback recommendations without an API key."""
    d_risk = result["diabetes_risk"]
    h_risk = result["heart_risk"]
    bmi = result["bmi"]
    glucose = form_data.get("glucose", 95)
    bp = form_data.get("blood_pressure", 120)
    smoking = form_data.get("smoking", "no")
    activity = form_data.get("physical_activity", 3)
    sleep = form_data.get("sleep_hours", 7)

    nutrition = []
    exercise = []

    # Glucose / Diabetes
    if glucose > 125 or d_risk > 50:
        nutrition += [
            "Adopt a low-glycaemic index (GI) diet — choose oats, legumes, and whole grains over refined carbs.",
            "Eat fibre-rich vegetables (broccoli, spinach, kale) at every meal to slow glucose absorption.",
            "Limit added sugars and ultra-processed foods; replace with nuts, seeds, and berries.",
        ]
    elif glucose > 100 or d_risk > 25:
        nutrition += [
            "Follow a Mediterranean-style diet: olive oil, fish, whole grains, and colourful vegetables.",
            "Include cinnamon, fenugreek, and turmeric — evidence-backed spices for insulin sensitivity.",
            "Eat smaller, more frequent meals to prevent blood glucose spikes.",
        ]
    else:
        nutrition += [
            "Maintain a balanced diet with a 50/25/25 macro split (carbs/protein/fat).",
            "Prioritise anti-inflammatory foods: fatty fish, avocados, dark leafy greens.",
            "Stay well-hydrated — aim for 2–3 litres of water daily.",
        ]

    # Blood pressure / Cardio
    if bp > 140 or h_risk > 50:
        nutrition += [
            "Follow a DASH diet: reduce sodium to <1,500 mg/day; increase potassium via bananas and sweet potatoes.",
            "Eliminate trans fats and saturated fats; replace with omega-3 sources like salmon and flaxseed.",
        ]
    elif bp > 120 or h_risk > 25:
        nutrition += [
            "Reduce processed and packaged foods — a major hidden source of sodium.",
            "Increase magnesium intake via dark chocolate (85%+), pumpkin seeds, and leafy greens.",
        ]
    else:
        nutrition.append("Continue including heart-healthy fats: avocado, olive oil, and fatty fish 2x per week.")

    # BMI
    if bmi > 30:
        nutrition.append("Target a 500 kcal/day caloric deficit using portion control and volumetric eating strategies.")
    elif bmi > 25:
        nutrition.append("Moderate caloric reduction with high protein intake (1.2 g/kg body weight) to preserve muscle mass.")

    # Exercise
    if activity < 2:
        exercise += [
            "Start with 20–30 minutes of brisk walking 5 days per week — this alone significantly reduces cardiovascular risk.",
            "Introduce bodyweight strength training (squats, push-ups) 2x per week to improve insulin sensitivity.",
            "Use a step counter; target 8,000 steps per day as an accessible baseline.",
        ]
    else:
        exercise += [
            "Perform 150+ minutes of Zone 2 cardio weekly (jogging, cycling, swimming) to build aerobic base.",
            "Add progressive resistance training 3x per week — focus on compound lifts to maximise metabolic effect.",
            "Include HIIT sessions (20 min, 2x/week) to rapidly improve cardiovascular fitness and glucose regulation.",
        ]

    if h_risk > 40:
        exercise.append("Monitor your heart rate during all exercise; stay within 50–75% of max HR (220 – age) for safe cardio zones.")
    if sleep < 6:
        exercise.append("Prioritise sleep recovery — restrict intense workouts to mornings if evening exercise disrupts sleep.")
    if smoking == "yes":
        exercise.append("Gradually increase exercise intensity to naturally curb smoking cravings — exercise reduces nicotine withdrawal severity.")

    # Summary and vital focus
    if d_risk > 60 or h_risk > 60:
        summary = f"Your profile indicates elevated metabolic and cardiovascular risk (Diabetes: {d_risk}%, Cardio: {h_risk}%). Immediate dietary intervention and consistent exercise are critical first steps — consult a physician for further evaluation."
        vital_focus = "Fasting Glucose & Blood Pressure — address these two markers first for maximum risk reduction."
    elif d_risk > 30 or h_risk > 30:
        summary = f"Moderate risk detected across one or more domains. Targeted lifestyle changes now can prevent escalation to high-risk territory within 12 months."
        vital_focus = "BMI & Physical Activity Level — improving both yields the strongest dual benefit for diabetes and heart health."
    else:
        summary = "Your current risk profile is in the healthy range. Sustaining your habits and monitoring annually will keep you on track."
        vital_focus = "Sleep Quality — often overlooked, adequate sleep is the single most powerful recovery and prevention tool available."

    return {
        "summary": summary,
        "nutrition": nutrition[:5],
        "exercise": exercise[:4],
        "vital_focus": vital_focus,
    }


def get_ai_recommendations(form_data, result):
    """Fetch personalized food and exercise recommendations from AI."""
    api_key = app.config.get("GROK_API_KEY")
    if not api_key:
        return _smart_fallback(form_data, result)

    bmi = result["bmi"]
    # Get top reasons for prompt
    d_reasons = ", ".join([e["reason"] for e in result["explanations"]["diabetes"]])
    h_reasons = ", ".join([e["reason"] for e in result["explanations"]["heart"]])

    prompt = f"""
    You are HealthGuardian AI, a world-class preventative medicine specialist and registered dietitian.
    Based on the patient data below, produce a highly specific, actionable health protocol. Be concrete — name actual foods, exercises, and quantities.

    PATIENT PROFILE:
    - Age: {form_data['age']} | Sex: {form_data['sex']} | BMI: {bmi}
    - Diabetes Risk: {result['diabetes_risk']}% ({result['diabetes_level']} risk)
    - Cardiovascular Risk: {result['heart_risk']}% ({result['heart_level']} risk)
    - Primary Risk Drivers (Diabetes): {d_reasons}
    - Primary Risk Drivers (Heart): {h_reasons}
    - Fasting Glucose: {form_data['glucose']} mg/dL
    - Systolic BP: {form_data['blood_pressure']} mmHg
    - Cholesterol: {form_data.get('cholesterol', 'N/A')} mg/dL
    - Exercise: {form_data.get('physical_activity', 0)} hrs/week
    - Sleep: {form_data.get('sleep_hours', 7)} hrs/night
    - Smoking: {form_data['smoking']} | Alcohol: {form_data.get('alcohol', 'none')}

    Return ONLY valid JSON in this exact structure:
    {{
        "summary": "2-sentence personalised summary highlighting the top priority action",
        "nutrition": ["Specific recommendation 1", "Specific recommendation 2", "Specific recommendation 3", "Specific recommendation 4"],
        "exercise": ["Specific recommendation 1", "Specific recommendation 2", "Specific recommendation 3", "Specific recommendation 4"],
        "vital_focus": "The single most impactful metric this patient should focus on improving"
    }}

    Be specific: mention exact foods, portion sizes, exercise durations, and heart rate zones where applicable. Tailor to the specific risk levels shown.
    """

    try:
        response = requests.post(
            "https://api.x.ai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": "grok-beta",
                "messages": [
                    {"role": "system", "content": "You are a clinical health AI. Respond only in valid JSON with no markdown wrapping."},
                    {"role": "user", "content": prompt}
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0.4
            },
            timeout=20
        )
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        return json.loads(content)
    except Exception as e:
        print(f"AI Recommendation Error: {str(e)}")
        return _smart_fallback(form_data, result)


def _build_email_html(username, result, form_data):
    """Build a rich HTML email body for the health report."""
    d_risk = result["diabetes_risk"]
    h_risk = result["heart_risk"]
    score = result["health_score"]
    profile = result["overall_profile"]
    bmi = result["bmi"]
    d_level = result["diabetes_level"]
    h_level = result["heart_level"]

    risk_color = {"Low": "#22d3a8", "Medium": "#f59e0b", "High": "#ff4f6a"}
    profile_color = {"Healthy Range": "#22d3a8", "Moderate Monitoring": "#f59e0b", "Needs Attention": "#ff4f6a"}
    score_color = "#22d3a8" if score >= 70 else "#f59e0b" if score >= 40 else "#ff4f6a"

    nutrition_items = "".join(
        f"<li style='padding:6px 0;border-bottom:1px solid #2a2d3e;color:#a0a4c0;font-size:14px;'>{item}</li>"
        for item in result.get("ai_protocol", {}).get("nutrition", [])
    )
    exercise_items = "".join(
        f"<li style='padding:6px 0;border-bottom:1px solid #2a2d3e;color:#a0a4c0;font-size:14px;'>{item}</li>"
        for item in result.get("ai_protocol", {}).get("exercise", [])
    )
    ai_summary = result.get("ai_protocol", {}).get("summary", "")
    vital_focus = result.get("ai_protocol", {}).get("vital_focus", "")
    now = datetime.utcnow().strftime("%d %B %Y, %H:%M UTC")

    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>HealthGuardian Report</title></head>
<body style="margin:0;padding:0;background:#07080d;font-family:'Helvetica Neue',Arial,sans-serif;">
<div style="max-width:620px;margin:0 auto;padding:32px 16px;">

  <!-- Header -->
  <div style="text-align:center;padding:40px 32px;background:linear-gradient(135deg,rgba(79,140,255,0.12),rgba(124,58,237,0.08));border:1px solid rgba(255,255,255,0.08);border-radius:20px;margin-bottom:24px;">
    <div style="font-size:11px;font-weight:700;letter-spacing:0.15em;color:#4f8cff;text-transform:uppercase;margin-bottom:12px;">HealthGuardian AI</div>
    <h1 style="margin:0;font-size:28px;font-weight:900;color:#f0f2ff;letter-spacing:-0.03em;">Your Health Report</h1>
    <p style="margin:8px 0 0;color:#7a7f99;font-size:14px;">Generated {now}</p>
    <p style="margin:4px 0 0;color:#7a7f99;font-size:13px;">Hi {username} 👋 Here's your personalised diagnostic summary.</p>
  </div>

  <!-- Vitality Score -->
  <div style="text-align:center;padding:32px;background:#0d0f18;border:1px solid rgba(255,255,255,0.07);border-radius:16px;margin-bottom:16px;">
    <div style="font-size:11px;font-weight:700;color:#7a7f99;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:8px;">Vitality Index</div>
    <div style="font-size:72px;font-weight:900;line-height:1;color:{score_color};letter-spacing:-0.04em;">{score}</div>
    <div style="font-size:14px;color:#4a4f6a;margin-top:4px;">out of 100</div>
    <div style="display:inline-block;margin-top:16px;padding:6px 20px;border-radius:999px;background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);font-size:12px;font-weight:700;color:{profile_color.get(profile,'#fff')};text-transform:uppercase;letter-spacing:0.08em;">{profile}</div>
  </div>

  <!-- Risk Metrics -->
  <div style="display:flex;gap:12px;margin-bottom:16px;">
    <div style="flex:1;padding:24px;background:#0d0f18;border:1px solid rgba(255,255,255,0.07);border-radius:16px;text-align:center;">
      <div style="font-size:11px;font-weight:700;color:#7a7f99;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:8px;">Diabetes Risk</div>
      <div style="font-size:36px;font-weight:900;color:{risk_color.get(d_level,'#fff')};letter-spacing:-0.03em;">{d_risk}%</div>
      <div style="margin-top:6px;padding:3px 12px;display:inline-block;border-radius:999px;font-size:11px;font-weight:700;background:rgba(255,255,255,0.04);color:{risk_color.get(d_level,'#fff')};">{d_level} Risk</div>
    </div>
    <div style="flex:1;padding:24px;background:#0d0f18;border:1px solid rgba(255,255,255,0.07);border-radius:16px;text-align:center;">
      <div style="font-size:11px;font-weight:700;color:#7a7f99;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:8px;">Cardio Risk</div>
      <div style="font-size:36px;font-weight:900;color:{risk_color.get(h_level,'#fff')};letter-spacing:-0.03em;">{h_risk}%</div>
      <div style="margin-top:6px;padding:3px 12px;display:inline-block;border-radius:999px;font-size:11px;font-weight:700;background:rgba(255,255,255,0.04);color:{risk_color.get(h_level,'#fff')};">{h_level} Risk</div>
    </div>
  </div>

  <!-- BMI -->
  <div style="padding:20px 24px;background:#0d0f18;border:1px solid rgba(255,255,255,0.07);border-radius:16px;margin-bottom:16px;display:flex;justify-content:space-between;align-items:center;">
    <span style="font-size:13px;color:#7a7f99;font-weight:600;">BMI</span>
    <span style="font-size:20px;font-weight:900;color:#f0f2ff;">{bmi}</span>
  </div>

  <!-- AI Summary -->
  <div style="padding:24px;background:linear-gradient(135deg,rgba(79,140,255,0.06),rgba(124,58,237,0.04));border:1px solid rgba(79,140,255,0.2);border-radius:16px;margin-bottom:16px;">
    <div style="font-size:11px;font-weight:700;color:#4f8cff;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:10px;">✦ AI Analysis</div>
    <p style="margin:0;color:#a0a4c0;font-size:14px;line-height:1.6;">{ai_summary}</p>
  </div>

  <!-- Nutrition -->
  <div style="padding:24px;background:#0d0f18;border:1px solid rgba(255,255,255,0.07);border-left:3px solid #4f8cff;border-radius:16px;margin-bottom:12px;">
    <div style="font-size:13px;font-weight:700;color:#f0f2ff;margin-bottom:12px;">🥗 Nutrition Strategy</div>
    <ul style="margin:0;padding-left:16px;list-style:none;">{nutrition_items}</ul>
  </div>

  <!-- Exercise -->
  <div style="padding:24px;background:#0d0f18;border:1px solid rgba(255,255,255,0.07);border-left:3px solid #22d3a8;border-radius:16px;margin-bottom:12px;">
    <div style="font-size:13px;font-weight:700;color:#f0f2ff;margin-bottom:12px;">🏋️ Physical Regimen</div>
    <ul style="margin:0;padding-left:16px;list-style:none;">{exercise_items}</ul>
  </div>

  <!-- Vital Focus -->
  <div style="padding:20px 24px;background:rgba(79,140,255,0.06);border:1px solid rgba(79,140,255,0.2);border-radius:16px;margin-bottom:24px;">
    <div style="font-size:11px;font-weight:700;color:#4f8cff;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:6px;">🎯 Primary Vital Focus</div>
    <div style="font-size:15px;font-weight:700;color:#f0f2ff;">{vital_focus}</div>
  </div>

  <!-- Footer -->
  <div style="text-align:center;padding-top:24px;border-top:1px solid rgba(255,255,255,0.06);">
    <p style="margin:0;font-size:12px;color:#4a4f6a;">This report is AI-generated for informational purposes only.</p>
    <p style="margin:6px 0 0;font-size:12px;color:#4a4f6a;">Always consult a qualified healthcare professional before making medical decisions.</p>
    <p style="margin:12px 0 0;font-size:11px;color:#3a3f5a;">HealthGuardian &copy; {datetime.utcnow().year}</p>
  </div>
</div>
</body>
</html>"""


def send_health_report_email(to_email, username, result, form_data):
    """Send the health diagnostic report to the user's email via Gmail SMTP."""
    sender = os.environ.get("MAIL_SENDER", "").strip()
    password = os.environ.get("MAIL_PASSWORD", "").strip()

    if not sender or not password or sender == "your_gmail@gmail.com":
        print("Email not configured — skipping report email.")
        return

    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = f"HealthGuardian — Your Health Report (Score: {result['health_score']}/100)"
        msg["From"] = f"HealthGuardian <{sender}>"
        msg["To"] = to_email

        html_body = _build_email_html(username, result, form_data)
        msg.attach(MIMEText(html_body, "html"))

        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(sender, password)
            server.sendmail(sender, to_email, msg.as_string())

        print(f"Health report emailed to {to_email}")
    except Exception as e:
        print(f"Email send error: {e}")


@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    if request.method == "GET":
        return render_template("predict.html")

    try:
        form_data = parse_form()
    except Exception as e:
        flash(f"Validation Error: {str(e)}", "error")
        return render_template("predict.html")

    try:
        feature_values = to_feature_vector(form_data)
        diabetes_model = app.config["DIABETES_MODEL"]
        heart_model = app.config["HEART_MODEL"]
        
        diabetes_vector = build_model_vector(diabetes_model, feature_values)
        heart_vector = build_model_vector(heart_model, feature_values)

        diabetes_prob = diabetes_model["model"].predict_proba(diabetes_vector)[0][1]
        heart_prob = heart_model["model"].predict_proba(heart_vector)[0][1]
    except Exception as e:
        flash("Diagnostic Engine Alignment Error. Please try again.", "error")
        return render_template("predict.html")

    diabetes_risk = diabetes_prob * 100
    heart_risk = heart_prob * 100

    # Clinical Guardrails: If all major biomarkers are in optimal clinical range, 
    # ensure the AI doesn't output an illogical "Medium/High" risk due to model bias.
    is_clinically_optimal = (
        float(form_data.get("glucose", 100)) < 95 and
        float(form_data.get("blood_pressure", 130)) < 120 and
        feature_values["bmi"] < 24.5 and
        form_data.get("smoking") == "no" and
        float(form_data.get("age", 50)) < 35
    )
    
    if is_clinically_optimal:
        # Scale down probability if markers are perfect - ensures UX consistency
        diabetes_risk *= 0.3
        heart_risk *= 0.3

    diabetes_risk = round(diabetes_risk, 2)
    heart_risk = round(heart_risk, 2)
    
    diabetes_level = get_risk_level(diabetes_risk)
    heart_level = get_risk_level(heart_risk)
    overall_profile = get_overall_profile(diabetes_level, heart_level)

    explanations = {
        "diabetes": explain_prediction(app.config["DIABETES_MODEL"], feature_values),
        "heart": explain_prediction(app.config["HEART_MODEL"], feature_values),
    }
    
    health_score = calculate_health_score(diabetes_risk, heart_risk, form_data)
    
    result_prelim = {
        "bmi": feature_values["bmi"],
        "diabetes_risk": diabetes_risk,
        "heart_risk": heart_risk,
        "diabetes_level": diabetes_level,
        "heart_level": heart_level,
        "explanations": explanations,
    }
    
    # Get AI Recommendations
    ai_protocol = get_ai_recommendations(form_data, result_prelim)

    # Get current user email for report
    user_row = get_db().execute("SELECT email, username FROM users WHERE id = ?", (session["user_id"],)).fetchone()

    db = get_db()
    db.execute(
        """
        INSERT INTO prediction_history (
            user_id, payload_json, diabetes_risk, diabetes_level, heart_risk, heart_level,
            health_score, explanations_json, tips_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            session["user_id"],
            json.dumps(form_data),
            diabetes_risk,
            diabetes_level,
            heart_risk,
            heart_level,
            health_score,
            json.dumps(explanations),
            json.dumps(ai_protocol),
            datetime.utcnow().isoformat(),
        ),
    )
    db.commit()

    result = {
        **result_prelim,
        "overall_profile": overall_profile,
        "explanations": explanations,
        "ai_protocol": ai_protocol,
        "health_score": health_score,
    }

    # Send email report in background (non-blocking)
    if user_row and user_row["email"]:
        threading.Thread(
            target=send_health_report_email,
            args=(user_row["email"], user_row["username"], result, form_data),
            daemon=True
        ).start()

    return render_template("result.html", result=result)


def calculate_health_score(diabetes_risk, heart_risk, form_data):
    base = 100 - ((diabetes_risk * 0.5) + (heart_risk * 0.5))
    modifiers = 0
    modifiers += 4 if form_data["physical_activity"] >= 4 else -4
    modifiers += 3 if 7 <= form_data["sleep_hours"] <= 8.5 else -3
    modifiers += -5 if form_data["smoking"] == "yes" else 3
    modifiers += -3 if form_data["alcohol"] == "frequent" else 1
    return round(max(0, min(100, base + modifiers)), 2)


def parse_form():
    parsed = {}
    parsed["sex"] = request.form.get("sex", "male")
    parsed["smoking"] = request.form.get("smoking", "no")
    parsed["alcohol"] = request.form.get("alcohol", "none")
    
    for key, (minimum, maximum) in INPUT_RULES.items():
        raw_val = request.form.get(key, "").strip()
        if raw_val == "":
            value = float(minimum)
        else:
            try:
                value = float(raw_val)
            except ValueError:
                raise ValueError(f"Please enter a valid number for {key.replace('_', ' ').title()}.")
        if value < minimum or value > maximum:
            raise ValueError(f"{key.replace('_', ' ').title()} must be between {minimum} and {maximum}.")
        parsed[key] = value
    
    bool_fields = ["stroke", "heart_disease_attack", "diff_walk", "fruits", "veggies", "any_healthcare", "no_doc_bc_cost"]
    for field in bool_fields:
        parsed[field] = 1.0 if request.form.get(field) == "yes" else 0.0
    
    def safe_float_get(key, default):
        try:
            return float(request.form.get(key, default))
        except (ValueError, TypeError):
            return float(default)

    parsed["gen_hlth"] = safe_float_get("gen_hlth", 3)
    parsed["income"] = safe_float_get("income", 5)
    parsed["education"] = safe_float_get("education", 4)
    return parsed


def get_overall_profile(diabetes_level, heart_level):
    if "High" in (diabetes_level, heart_level):
        return "Needs Attention"
    if "Medium" in (diabetes_level, heart_level):
        return "Moderate Monitoring"
    return "Healthy Range"


def compute_dashboard_stats(history):
    if not history:
        return {
            "total_predictions": 0, "avg_diabetes_risk": 0, "avg_heart_risk": 0,
            "avg_health_score": 0, "last_health_score": 0, "health_score_delta": 0,
            "high_risk_events": 0,
        }
    total = len(history)
    avg_diabetes = round(sum(item["diabetes_risk"] for item in history) / total, 2)
    avg_heart = round(sum(item["heart_risk"] for item in history) / total, 2)
    avg_score = round(sum(item["health_score"] for item in history) / total, 2)
    high_risk = sum(1 for item in history if item["diabetes_level"] == "High" or item["heart_level"] == "High")
    last_score = history[-1]["health_score"]
    previous = history[-2]["health_score"] if total > 1 else last_score
    delta = round(last_score - previous, 2)
    return {
        "total_predictions": total, "avg_diabetes_risk": avg_diabetes,
        "avg_heart_risk": avg_heart, "avg_health_score": avg_score,
        "last_health_score": last_score, "health_score_delta": delta,
        "high_risk_events": high_risk,
    }


def get_current_user():
    user_id = session.get("user_id")
    if not user_id:
        return None
    return get_db().execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()


@app.route("/")
def home():
    return render_template("home.html", user=get_current_user())


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"].strip()
        email = request.form["email"].strip().lower()
        password = request.form["password"]
        if not username or not email or not password:
            flash("All fields are required.", "error")
            return render_template("register.html")
        db = get_db()
        try:
            db.execute(
                "INSERT INTO users (username, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (username, email, generate_password_hash(password), datetime.utcnow().isoformat()),
            )
            db.commit()
            flash("Account created. Please login.", "success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Username or email already exists.", "error")
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]
        user = get_db().execute(
            "SELECT * FROM users WHERE username = ? OR email = ?",
            (username, username.lower()),
        ).fetchone()
        if not user or not check_password_hash(user["password_hash"], password):
            flash("Invalid credentials.", "error")
            return render_template("login.html")
        session.clear()
        session["user_id"] = user["id"]
        session["username"] = user["username"]
        flash("Logged in successfully.", "success")
        return redirect(url_for("predict"))
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("home"))


@app.route("/dashboard")
@login_required
def dashboard():
    days = request.args.get("days", "all")
    time_filter = ""
    params = [session["user_id"]]
    if days in {"7", "30", "90"}:
        time_filter = " AND datetime(created_at) >= datetime('now', ?)"
        params.append(f"-{days} days")
    rows = get_db().execute(
        f"SELECT id, diabetes_risk, heart_risk, health_score, created_at, diabetes_level, heart_level FROM prediction_history WHERE user_id = ? {time_filter} ORDER BY id DESC",
        tuple(params),
    ).fetchall()
    history = [dict(r) for r in rows]
    history.reverse()
    labels = [datetime.fromisoformat(item["created_at"]).strftime("%d %b") for item in history]
    diabetes_series = [item["diabetes_risk"] for item in history]
    heart_series = [item["heart_risk"] for item in history]
    score_series = [item["health_score"] for item in history]
    stats = compute_dashboard_stats(history)
    return render_template(
        "dashboard.html", history=list(reversed(history)), chart_labels=labels,
        diabetes_series=diabetes_series, heart_series=heart_series,
        score_series=score_series, stats=stats, selected_days=days,
    )


@app.route("/health")
def health_check():
    diabetes_loaded = "DIABETES_MODEL" in app.config and app.config["DIABETES_MODEL"] is not None
    heart_loaded = "HEART_MODEL" in app.config and app.config["HEART_MODEL"] is not None
    return {
        "status": "healthy" if (diabetes_loaded and heart_loaded) else "unhealthy",
        "models": {
            "diabetes": "loaded" if diabetes_loaded else "failed",
            "heart": "loaded" if heart_loaded else "failed"
        }
    }


@app.route("/history/export")
@login_required
def export_history():
    rows = get_db().execute(
        "SELECT created_at, diabetes_risk, diabetes_level, heart_risk, heart_level, health_score FROM prediction_history WHERE user_id = ? ORDER BY id DESC",
        (session["user_id"],),
    ).fetchall()
    output = StringIO()
    csv_writer = writer(output)
    csv_writer.writerow(["created_at", "diabetes_risk", "diabetes_level", "heart_risk", "heart_level", "health_score"])
    for row in rows:
        csv_writer.writerow([row["created_at"], row["diabetes_risk"], row["diabetes_level"], row["heart_risk"], row["heart_level"], row["health_score"]])
    return Response(output.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment;filename=healthguardian_history.csv"})


@app.errorhandler(FileNotFoundError)
def handle_model_not_found(error):
    return (
        render_template(
            "home.html",
            user=get_current_user(),
            startup_error=str(error),
        ),
        500,
    )


def configure_app():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    app.config["DATABASE"] = os.path.join(base_dir, "database.db")
    with app.app_context():
        init_db()
    app.config["DIABETES_MODEL"] = load_model(os.path.join(base_dir, "model", "diabetes_model.pkl"))
    app.config["HEART_MODEL"] = load_model(os.path.join(base_dir, "model", "heart_model.pkl"))
    app.config["GROK_API_KEY"] = os.environ.get("GROK_API_KEY", "")


# Initialize models and DB at import time (required for gunicorn/production)
configure_app()

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=7860)
