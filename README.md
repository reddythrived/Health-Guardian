---
title: Health Guardian
emoji: 🏥
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Health Guardian — AI Health Risk Prediction Platform

HealthGuardian is a production-ready AI-powered web application that predicts **Diabetes** and **Cardiovascular** risk using trained ML models, provides personalized nutrition and exercise recommendations via Grok AI, and tracks your health history over time.

## Features

- 🧠 **AI Risk Assessment** — Diabetes & Heart disease risk prediction using XGBoost + LightGBM ensemble models
- 🥗 **Personalized Health Protocol** — AI-generated nutrition & exercise plans via Grok API
- 📊 **Analytics Dashboard** — Track your health score and risk trends over time
- 📧 **Email Reports** — Receive a detailed HTML health report after each prediction
- 🔒 **User Accounts** — Secure registration, login, and prediction history

## Tech Stack

- **Backend**: Python, Flask, Gunicorn
- **ML Models**: scikit-learn, XGBoost, LightGBM, imbalanced-learn
- **Database**: SQLite
- **AI**: Grok (xAI) API
- **Frontend**: Jinja2 templates, vanilla CSS/JS

## Environment Variables (Secrets)

Set these in HF Space → Settings → Variables and Secrets:

| Variable | Description |
|---|---|
| `GROK_API_KEY` | xAI Grok API key for AI recommendations |
| `SECRET_KEY` | Flask session secret key |
| `MAIL_SENDER` | Gmail address for sending reports |
| `MAIL_PASSWORD` | Gmail App Password |

## Local Development

```bash
pip install -r requirements.txt
python train_models.py   # Only needed first time
python app.py
```
