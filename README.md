---

title: Health Guardian
emoji: 🏥
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
-------------

# 🏥 Health Guardian — AI-Powered Health Risk Prediction Platform

**Health Guardian** is a production-ready AI-powered healthcare platform that predicts **Diabetes** and **Cardiovascular Disease** risk using advanced machine learning models. It provides personalized nutrition and exercise recommendations powered by **Grok AI**, stores prediction history, and generates detailed health reports via email.

## 🚀 Live Demo

🌐 **Application:** https://reddythrived.pythonanywhere.com/

## ✨ Features

* 🧠 **AI Health Risk Prediction**

  * Predicts **Diabetes** risk
  * Predicts **Heart Disease** risk
  * Uses an ensemble of **XGBoost** and **LightGBM** models for improved accuracy

* 🥗 **Personalized Health Recommendations**

  * AI-generated diet plans
  * Customized exercise routines
  * Lifestyle improvement suggestions using the **Grok (xAI) API**

* 📊 **Health Analytics Dashboard**

  * View previous predictions
  * Track health scores over time
  * Monitor risk trends

* 📧 **Automated Email Reports**

  * Sends professional HTML health reports
  * Includes prediction results and AI recommendations

* 🔒 **Secure Authentication**

  * User Registration
  * Secure Login
  * Prediction history stored for each user

## 🛠️ Tech Stack

### Backend

* Python
* Flask
* Gunicorn

### Machine Learning

* Scikit-learn
* XGBoost
* LightGBM
* imbalanced-learn

### Database

* SQLite

### AI Integration

* Grok (xAI) API

### Frontend

* Jinja2 Templates
* HTML5
* CSS3
* JavaScript

## 🔑 Environment Variables

Configure the following secrets in your deployment environment (e.g., Hugging Face Spaces → **Settings → Variables and Secrets**):

| Variable        | Description                                     |
| --------------- | ----------------------------------------------- |
| `GROK_API_KEY`  | xAI Grok API key for AI-powered recommendations |
| `SECRET_KEY`    | Flask secret key for session management         |
| `MAIL_SENDER`   | Gmail address used to send health reports       |
| `MAIL_PASSWORD` | Gmail App Password                              |

## 💻 Local Development

```bash
# Clone the repository
git clone <repository-url>

# Move into project folder
cd health-guardian

# Install dependencies
pip install -r requirements.txt

# Train ML models (only required once)
python train_models.py

# Run the application
python app.py
```

The application will be available at:

```
http://127.0.0.1:5000
```

## 📈 ML Models

The platform combines multiple machine learning algorithms to improve prediction performance:

* **XGBoost**
* **LightGBM**
* **Ensemble Prediction**

This ensemble approach improves robustness, accuracy, and generalization compared to using a single model.

## 📬 Contact

For questions, feedback, or collaboration, feel free to reach out through the project repository.

## 🌐 Live Application

**Health Guardian:** https://reddythrived.pythonanywhere.com/
