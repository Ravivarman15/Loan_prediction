# 🏦 Loan Prediction AI — Streamlit ML Dashboard

A production-ready, portfolio-grade Machine Learning web application that predicts
whether a loan application will be **Approved** or **Rejected** in real time, powered
by a `RandomForestClassifier` and a modern Streamlit dashboard.

> Built end-to-end: synthetic data generation → preprocessing → model training →
> interactive UI → cloud deployment.

---

## 📌 Project Overview

| Item               | Details                                                  |
| ------------------ | -------------------------------------------------------- |
| **Goal**           | Predict loan approval from applicant + financial details |
| **Algorithm**      | Random Forest Classifier (scikit-learn)                  |
| **Dataset**        | 1,200-row realistic synthetic dataset (auto-generated)   |
| **UI**             | Streamlit dashboard with custom CSS                      |
| **Deployment**     | Streamlit Cloud · Hugging Face Spaces · Render           |
| **Language**       | Python 3.9+                                              |

---

## ✨ Features

- 🎨 **Modern AI dashboard UI** with custom CSS, gradients, glassmorphism cards
- 🌗 **Dark / Light theme** toggle from the sidebar
- 🔮 **Real-time loan prediction** with probability score
- 🧠 **Per-application explanations** describing *why* the model decided as it did
- 📊 **Interactive insights page** — feature importance, distributions, approval rates
- 🧪 **One-click sample predictions** (strong, borderline, weak applicants)
- ✅ **Clean error handling** when artefacts are missing
- ☁️ **Deploy-ready** for Streamlit Community Cloud, HF Spaces, and Render

---

## 📁 Project Structure

```
loan-prediction-app/
│
├── app.py               # Streamlit web application
├── train_model.py       # Full training pipeline
├── model.pkl            # Trained model + encoders (generated)
├── dataset.csv          # Synthetic dataset (generated)
├── requirements.txt     # Python dependencies
├── README.md            # You are here
├── .gitignore
└── assets/
    └── banner.png       # Optional banner image
```

---

## 🛠️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/loan-prediction-app.git
cd loan-prediction-app
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Run Locally

### Step 1 — Train the model (one-time)

```bash
python train_model.py
```

This generates `dataset.csv` and `model.pkl`, and prints the test-set accuracy.

### Step 2 — Launch the Streamlit app

```bash
streamlit run app.py
```

Open the printed URL (default: `http://localhost:8501`) in your browser.

---

## ☁️ Deployment Guides

### A. Streamlit Community Cloud (recommended, free)

1. Push the project to a public GitHub repository.
2. Go to <https://share.streamlit.io>.
3. Click **New app** → pick your repo → set **Main file path** to `app.py`.
4. Click **Deploy**. Streamlit will install `requirements.txt` automatically.
5. After the first deploy, run `python train_model.py` locally and **commit the
   resulting `model.pkl` and `dataset.csv`** so the cloud app can load them.
   *(Alternatively, call `train_model.main()` from `app.py` on first run.)*

### B. Hugging Face Spaces

1. Create a new Space → SDK: **Streamlit**.
2. Push this repository to the Space remote.
3. Make sure `app.py`, `requirements.txt`, and `model.pkl` are at the repo root.
4. The Space will build automatically and host your app at
   `https://huggingface.co/spaces/<user>/<space-name>`.

### C. Render

1. Create a **New Web Service** on <https://render.com>.
2. Connect your GitHub repo.
3. Use these settings:
   - **Build Command:** `pip install -r requirements.txt && python train_model.py`
   - **Start Command:** `streamlit run app.py --server.port=$PORT --server.address=0.0.0.0`
4. Click **Create Web Service**.

---

## 📤 GitHub Upload Guide

```bash
# inside loan-prediction-app/
git init
git add .
git commit -m "Initial commit: Loan Prediction AI"
git branch -M main
git remote add origin https://github.com/<your-username>/loan-prediction-app.git
git push -u origin main
```

> 💡 If `model.pkl` is large, consider committing it anyway (it's needed for cloud
> deployment), or generate it during the build step (see the Render guide above).

---

## 🖼️ Screenshots

> Add screenshots of the dashboard here once you deploy:
>
> - `assets/screenshot-home.png`
> - `assets/screenshot-predict.png`
> - `assets/screenshot-insights.png`

---

## 🔮 Future Improvements

- 🧪 Add SHAP-based local explanations
- 🗂️ Allow CSV batch predictions
- 📥 Export prediction reports as PDF
- 🔐 Add user authentication for protected dashboards
- 📡 Wire up a real loan dataset (e.g., Kaggle)
- 🤖 Try gradient boosting (XGBoost / LightGBM) and compare
- 📲 Build a REST API (FastAPI) and a mobile-friendly frontend

---

## 👨‍💻 Author

Built as a portfolio project for AI/ML internships, placements, and resumes.
Feel free to fork, star ⭐, and use it in your own portfolio.

---

## 📜 License

MIT — use freely with attribution.
