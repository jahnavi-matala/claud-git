# GuardSignal AI — Real-Time Harassment & Abuse Detection

**AI-Enabled Real-Time Detection of Harassment and Abusive Behavior via Communication Analysis**

A final-year project that analyzes text communication (pasted text or uploaded `.txt` / `.pdf` / `.docx` files) and uses a trained machine learning model to detect harassment, bullying, threats, hate speech, and related abusive content — returning a risk level, toxicity score, confidence score, and actionable recommendations.

---

## ✨ Features

- Landing page with animated gradient hero and feature highlights
- User registration / login / logout with hashed passwords and session-based auth
- Paste text **or** upload a `.txt`, `.pdf`, or `.docx` file for analysis
- ML pipeline (TF-IDF + Logistic Regression) classifying into 10 categories:
  Safe, Bullying, Harassment, Cyberbullying, Threat, Hate Speech, Profanity,
  Sexual Harassment, Discrimination, Insult
- Toxicity score, confidence score, and 4-level risk rating (Low / Moderate / High / Critical)
- AI-style insight summary, highlighted offensive words, and severity-based recommendations
- Interactive Chart.js visualizations: bar chart of category scores, radar chart of the abuse profile, pie chart of safe vs. toxic
- Personal dashboard with stats (total analyses, high-risk cases, average toxicity) and recent activity
- Searchable / filterable detection history with delete support
- Admin dashboard: user/report counts, most common abuse categories, report management
- Responsive purple/blue glassmorphism UI built with Bootstrap 5 + custom CSS

---

## 🧱 Tech Stack

| Layer | Technology |
|---|---|
| Frontend | HTML5, CSS3, Bootstrap 5, JavaScript, Chart.js, Font Awesome |
| Backend | Python, Flask |
| Database | SQLite (file-based, see `db.py` — swappable for MySQL) |
| ML | scikit-learn, pandas, numpy, NLTK, joblib (TF-IDF + Logistic Regression) |
| File parsing | pypdf (.pdf), python-docx (.docx) |
| Deployment | Render + Gunicorn |

---

## 📂 Folder Structure

```
harassment-detector/
├── app.py                  # Main Flask application (routes, auth, analysis flow)
├── db.py                   # SQLite schema + connection helpers
├── file_utils.py           # .txt / .pdf / .docx text extraction
├── requirements.txt
├── Procfile                 # Render/Gunicorn start command
├── runtime.txt              # Python version pin
├── README.md
├── templates/
│   ├── base.html
│   ├── index.html            # Landing page
│   ├── login.html
│   ├── register.html
│   ├── dashboard.html
│   ├── analyze.html
│   ├── result.html
│   ├── history.html
│   └── admin.html
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   └── images/
├── models/
│   ├── train_model.py        # Trains and saves model.pkl / vectorizer.pkl
│   ├── predict.py             # Loads model, runs inference, builds insights
│   ├── model.pkl              # (generated after training)
│   └── vectorizer.pkl         # (generated after training)
├── dataset/
│   ├── generate_dataset.py   # Generates the synthetic training dataset
│   └── harassment_dataset.csv
├── uploads/                  # Temp storage for uploaded files (cleared after use)
└── reports/                  # Reserved for generated PDF reports
```

---

## 🚀 Getting Started (Local Setup)

### 1. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate the dataset (already included, but regenerate anytime)

```bash
python dataset/generate_dataset.py
```

### 4. Train the ML model

```bash
python models/train_model.py
```

This creates `models/model.pkl` and `models/vectorizer.pkl`.

### 5. Run the app

```bash
python app.py
```

Visit **http://127.0.0.1:5000**

A demo admin account is seeded automatically:
- **Email:** `admin@example.com`
- **Password:** `Admin@123`

> Change this password before any real deployment.

---

## 🤖 About the Machine Learning Model

This prototype trains on a **synthetic dataset** (`dataset/generate_dataset.py`) built from templated phrase patterns across the 10 target categories. It is designed to demonstrate a complete, working ML pipeline — text cleaning, TF-IDF vectorization, and a Logistic Regression classifier — end to end.

Because the synthetic data is templated, the model scores near-perfect accuracy on its own held-out test split. **This is expected for a demo dataset, not a measure of real-world performance.** For a genuine deployment or a more rigorous academic evaluation, replace `harassment_dataset.csv` with a properly labeled real-world dataset (e.g. a vetted cyberbullying/hate-speech corpus) and re-run `train_model.py` — no other code changes are required, since the rest of the pipeline (TF-IDF + Logistic Regression + Flask integration) is dataset-agnostic.

---

## 🗄️ Database Schema

**users**
| Column | Type |
|---|---|
| id | INTEGER PK |
| name | TEXT |
| email | TEXT UNIQUE |
| password | TEXT (hashed) |
| role | TEXT (`user` / `admin`) |
| created_at | TEXT |

**analysis**
| Column | Type |
|---|---|
| id | INTEGER PK |
| user_id | INTEGER FK → users.id |
| message | TEXT |
| prediction | TEXT (category) |
| toxicity_score | REAL |
| confidence | REAL |
| risk_level | TEXT |
| recommendation | TEXT |
| created_at | TEXT |

### Switching to MySQL

The app uses plain `sqlite3` (see `db.py`) rather than an ORM, to keep dependencies minimal. To switch to MySQL:
1. Install `mysql-connector-python` or `PyMySQL`.
2. Replace `get_connection()` in `db.py` with a MySQL connection.
3. Update the `CREATE TABLE` syntax (MySQL uses `AUTO_INCREMENT` instead of `AUTOINCREMENT`) and placeholder style (`%s` instead of `?`).

---

## ☁️ Deployment on Render

1. Push this project to a GitHub repository.
2. On Render, create a new **Web Service** and connect the repo.
3. Render will detect `requirements.txt` and `Procfile` automatically.
   - **Build command:** `pip install -r requirements.txt`
   - **Start command:** `gunicorn app:app` (from `Procfile`)
4. Before first deploy, make sure the model has been trained at least once (commit `models/model.pkl` and `models/vectorizer.pkl`, or add a build step that runs `python models/train_model.py`).
5. Set a `SECRET_KEY` environment variable in the Render dashboard for production use.

---

## 🔒 Security Notes

- Passwords are hashed with Werkzeug's `generate_password_hash` (never stored in plain text).
- Sessions are server-side via Flask's signed session cookies; set a strong `SECRET_KEY` in production.
- All Jinja2 templates auto-escape HTML output, mitigating basic XSS.
- SQL queries use parameterized placeholders (`?`) throughout — no string-concatenated SQL.
- File uploads are restricted by extension (`.txt`, `.pdf`, `.docx`), size-limited (5MB), and deleted from disk immediately after text extraction.

---

## 📌 Roadmap / Possible Extensions

This prototype intentionally focuses on the core flow (auth → analyze → result → history → basic admin). Natural next additions:
- PDF report export of individual results (charts + recommendations) using `reportlab`
- Line chart of toxicity trend over time on the dashboard (an API stub already exists at `/api/history-trend`)
- Flask Blueprints to split routes into `auth`, `analysis`, `admin` modules as the codebase grows
- Real-world labeled dataset in place of the synthetic one, with periodic retraining

---

## 👤 Author

Final-year project — *AI-Enabled Real-Time Detection of Harassment and Abusive Behavior via Communication Analysis*.
