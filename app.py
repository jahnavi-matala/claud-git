"""
app.py
------
AI-Enabled Real-Time Detection of Harassment and Abusive Behavior
via Communication Analysis.

Main Flask application. Run locally with:

    python app.py

Then open http://127.0.0.1:5000
"""

import os
import sys
from functools import wraps

from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

import db
from file_utils import allowed_file, extract_text

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
from predict import analyze_message  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
MAX_MESSAGE_LENGTH = 8000  # characters, basic input-size guard

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB upload limit

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
db.init_db()
# Seed a default admin account for the demo (change password after first login).
db.seed_admin("admin@example.com", generate_password_hash("Admin@123"))


# ---------------------------------------------------------------------------
# Helpers / decorators
# ---------------------------------------------------------------------------

def login_required(view_func):
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    return wrapped


def admin_required(view_func):
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        if session.get("role") != "admin":
            flash("Admin access only.", "danger")
            return redirect(url_for("dashboard"))
        return view_func(*args, **kwargs)

    return wrapped


def get_current_user():
    if "user_id" not in session:
        return None
    with db.db_cursor() as cur:
        cur.execute("SELECT id, name, email, role FROM users WHERE id = ?", (session["user_id"],))
        return cur.fetchone()


# ---------------------------------------------------------------------------
# Public pages
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not name or not email or not password:
            flash("All fields are required.", "danger")
            return render_template("register.html")

        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "danger")
            return render_template("register.html")

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return render_template("register.html")

        with db.db_cursor() as cur:
            cur.execute("SELECT id FROM users WHERE email = ?", (email,))
            if cur.fetchone() is not None:
                flash("An account with that email already exists.", "danger")
                return render_template("register.html")

            cur.execute(
                "INSERT INTO users (name, email, password, role) VALUES (?, ?, ?, 'user')",
                (name, email, generate_password_hash(password)),
            )

        flash("Account created successfully. Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        with db.db_cursor() as cur:
            cur.execute("SELECT * FROM users WHERE email = ?", (email,))
            user = cur.fetchone()

        if user is None or not check_password_hash(user["password"], password):
            flash("Invalid email or password.", "danger")
            return render_template("login.html")

        session["user_id"] = user["id"]
        session["user_name"] = user["name"]
        session["role"] = user["role"]
        flash(f"Welcome back, {user['name']}!", "success")

        if user["role"] == "admin":
            return redirect(url_for("admin_dashboard"))
        return redirect(url_for("dashboard"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("index"))


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

@app.route("/dashboard")
@login_required
def dashboard():
    user_id = session["user_id"]
    with db.db_cursor() as cur:
        cur.execute("SELECT COUNT(*) AS c FROM analysis WHERE user_id = ?", (user_id,))
        total_analyses = cur.fetchone()["c"]

        cur.execute(
            "SELECT COUNT(*) AS c FROM analysis WHERE user_id = ? AND risk_level IN ('High', 'Critical')",
            (user_id,),
        )
        high_risk_cases = cur.fetchone()["c"]

        cur.execute("SELECT AVG(toxicity_score) AS avg_score FROM analysis WHERE user_id = ?", (user_id,))
        row = cur.fetchone()
        avg_toxicity = round(row["avg_score"], 1) if row and row["avg_score"] is not None else 0

        cur.execute(
            "SELECT * FROM analysis WHERE user_id = ? ORDER BY created_at DESC LIMIT 5",
            (user_id,),
        )
        recent = cur.fetchall()

    return render_template(
        "dashboard.html",
        total_analyses=total_analyses,
        high_risk_cases=high_risk_cases,
        avg_toxicity=avg_toxicity,
        recent=recent,
    )


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

@app.route("/analyze", methods=["GET", "POST"])
@login_required
def analyze():
    if request.method == "POST":
        text = request.form.get("message", "").strip()
        uploaded_file = request.files.get("file")

        if uploaded_file and uploaded_file.filename:
            if not allowed_file(uploaded_file.filename):
                flash("Unsupported file type. Please upload .txt, .pdf, or .docx.", "danger")
                return render_template("analyze.html")

            filename = secure_filename(uploaded_file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            uploaded_file.save(filepath)

            try:
                extracted = extract_text(filepath)
            except Exception as exc:
                flash(f"Could not read file: {exc}", "danger")
                return render_template("analyze.html")
            finally:
                # Clean up the uploaded file after extracting its text.
                if os.path.exists(filepath):
                    os.remove(filepath)

            text = extracted.strip()

        if not text:
            flash("Please paste a message or upload a file to analyze.", "danger")
            return render_template("analyze.html")

        if len(text) > MAX_MESSAGE_LENGTH:
            text = text[:MAX_MESSAGE_LENGTH]
            flash("Message was too long and has been truncated for analysis.", "warning")

        result = analyze_message(text)

        with db.db_cursor() as cur:
            cur.execute(
                """INSERT INTO analysis
                   (user_id, message, prediction, toxicity_score, confidence, risk_level, recommendation)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    session["user_id"],
                    text,
                    result["category"],
                    result["toxicity_score"],
                    result["confidence"],
                    result["risk_level"],
                    result["recommendation"],
                ),
            )
            analysis_id = cur.lastrowid

        return redirect(url_for("result", analysis_id=analysis_id))

    return render_template("analyze.html")


@app.route("/result/<int:analysis_id>")
@login_required
def result(analysis_id):
    with db.db_cursor() as cur:
        cur.execute(
            "SELECT * FROM analysis WHERE id = ? AND user_id = ?",
            (analysis_id, session["user_id"]),
        )
        record = cur.fetchone()

    if record is None:
        flash("Analysis not found.", "danger")
        return redirect(url_for("dashboard"))

    # Re-run lightweight derived data (highlighted words, category scores,
    # insight) for display purposes without re-storing it.
    result_data = analyze_message(record["message"])

    return render_template("result.html", record=record, result_data=result_data)


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------

@app.route("/history")
@login_required
def history():
    search = request.args.get("search", "").strip()
    risk_filter = request.args.get("risk", "").strip()

    query = "SELECT * FROM analysis WHERE user_id = ?"
    params = [session["user_id"]]

    if search:
        query += " AND message LIKE ?"
        params.append(f"%{search}%")

    if risk_filter:
        query += " AND risk_level = ?"
        params.append(risk_filter)

    query += " ORDER BY created_at DESC"

    with db.db_cursor() as cur:
        cur.execute(query, params)
        records = cur.fetchall()

    return render_template("history.html", records=records, search=search, risk_filter=risk_filter)


@app.route("/history/delete/<int:analysis_id>", methods=["POST"])
@login_required
def delete_history(analysis_id):
    with db.db_cursor() as cur:
        cur.execute(
            "DELETE FROM analysis WHERE id = ? AND user_id = ?",
            (analysis_id, session["user_id"]),
        )
    flash("Analysis record deleted.", "info")
    return redirect(url_for("history"))


# ---------------------------------------------------------------------------
# Admin
# ---------------------------------------------------------------------------

@app.route("/admin")
@admin_required
def admin_dashboard():
    with db.db_cursor() as cur:
        cur.execute("SELECT COUNT(*) AS c FROM users WHERE role = 'user'")
        total_users = cur.fetchone()["c"]

        cur.execute("SELECT COUNT(*) AS c FROM analysis")
        total_analyses = cur.fetchone()["c"]

        cur.execute("SELECT COUNT(*) AS c FROM analysis WHERE risk_level IN ('High', 'Critical')")
        high_risk = cur.fetchone()["c"]

        cur.execute(
            """SELECT prediction, COUNT(*) AS c FROM analysis
               GROUP BY prediction ORDER BY c DESC"""
        )
        category_breakdown = [dict(row) for row in cur.fetchall()]

        cur.execute(
            "SELECT a.*, u.name AS user_name FROM analysis a JOIN users u ON a.user_id = u.id ORDER BY a.created_at DESC LIMIT 20"
        )
        recent_reports = cur.fetchall()

    return render_template(
        "admin.html",
        total_users=total_users,
        total_analyses=total_analyses,
        high_risk=high_risk,
        category_breakdown=category_breakdown,
        recent_reports=recent_reports,
    )


@app.route("/admin/delete/<int:analysis_id>", methods=["POST"])
@admin_required
def admin_delete_report(analysis_id):
    with db.db_cursor() as cur:
        cur.execute("DELETE FROM analysis WHERE id = ?", (analysis_id,))
    flash("Report deleted.", "info")
    return redirect(url_for("admin_dashboard"))


# ---------------------------------------------------------------------------
# JSON API (used by Chart.js on the dashboard / result pages)
# ---------------------------------------------------------------------------

@app.route("/api/history-trend")
@login_required
def api_history_trend():
    with db.db_cursor() as cur:
        cur.execute(
            """SELECT date(created_at) AS day, AVG(toxicity_score) AS avg_score
               FROM analysis WHERE user_id = ?
               GROUP BY date(created_at) ORDER BY day ASC LIMIT 30""",
            (session["user_id"],),
        )
        rows = cur.fetchall()

    return jsonify(
        {
            "labels": [r["day"] for r in rows],
            "scores": [round(r["avg_score"], 1) for r in rows],
        }
    )


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "1") == "1"
    app.run(debug=debug_mode, host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
