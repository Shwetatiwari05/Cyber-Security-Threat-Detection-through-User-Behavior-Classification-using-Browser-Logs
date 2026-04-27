# 🛡️ UALRIS — User Activity Log Risk Intelligence System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)

**A cybersecurity-focused Machine Learning system that extracts real browser history from Chrome's SQLite database, engineers behavioral features, trains a classification model, and displays live risk intelligence in a Streamlit dashboard.**

[Features](#-features) • [Project Structure](#-project-structure) • [Installation](#-installation) • [Usage](#-usage) • [Screenshots](#-dashboard-preview) • [How It Works](#-how-it-works)

</div>

---

## 📌 Overview

UALRIS is a local cybersecurity tool that reads your **real Chrome browser history**, converts raw browsing logs into structured ML features, and classifies each session as **Normal** or **Suspicious** using machine learning.

It is designed to help:
- 🔍 Security analysts monitor user behavior patterns
- 🚨 Detect automated browsing, credential stuffing, or unusual access
- 📊 Visualize browsing activity with an interactive Streamlit dashboard

> ⚠️ **For authorized, personal, and educational use only.** This tool reads local browser data and should only be run on systems you own or have explicit permission to analyze.

---

## ✨ Features

- ✅ Extracts **real data** from Chrome's SQLite `History` database
- ✅ Falls back gracefully to a manually exported `history.csv`
- ✅ Automatic feature engineering — no manual labeling required
- ✅ Trains and compares **3 ML models** (Random Forest, Decision Tree, Logistic Regression)
- ✅ Auto-selects the best performing model
- ✅ Generates a **risk score (0–100)** per session
- ✅ Interactive **Streamlit dashboard** with dark cybersecurity theme
- ✅ Real-time alerts when suspicious activity exceeds threshold
- ✅ No matplotlib required — pure Plotly visualizations

---

## 🗂️ Project Structure

```
browser_history_ml/
│
├── extract_history.py      # Phase 1 — Extract Chrome SQLite history → history.csv
├── preprocess.py           # Phase 2 — Feature engineering → processed_history.csv
├── train_model.py          # Phase 3 — Train ML classifier → model.pkl
├── app.py                  # Phase 4 — Streamlit dashboard
│
├── history.csv             # Raw browser history (auto-generated or manually placed)
├── processed_history.csv   # Feature-engineered dataset (auto-generated)
├── model.pkl               # Trained ML model bundle (auto-generated)
│
└── README.md
```

---

## 🔧 Feature Engineering

Raw browser history is converted into the following ML features:

| Feature | Description |
|---|---|
| `domain` | Website extracted from URL or page title |
| `hour_of_day` | Hour of the visit (0–23) |
| `time_gap` | Seconds between consecutive visits |
| `visit_frequency` | How many times this domain was visited |
| `is_search_activity` | 1 if it's a search query, else 0 |
| `is_burst` | 1 if visits are < 5 seconds apart (bot-like) |
| `is_night` | 1 if visited between 11 PM – 5 AM |

---

## 🤖 ML Classification Logic

Sessions are auto-labeled using cybersecurity heuristics:

```
SUSPICIOUS (label = 1) if ≥ 2 of:
  ├── visit_frequency > 75th percentile
  ├── is_burst == 1  (rapid automated visits)
  ├── is_night == 1  (unusual hour access)
  └── is_search == 1 AND frequency > median
```

Three models are trained and the best accuracy one is saved:

| Model | Notes |
|---|---|
| 🌲 Random Forest | Usually best performer |
| 🌿 Decision Tree | Fast, interpretable |
| 📉 Logistic Regression | Strong baseline |

---

## 💻 Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/ualris.git
cd ualris
```

### 2. Install dependencies

```bash
pip install pandas scikit-learn streamlit plotly
```

> No matplotlib needed — all visualizations use Plotly.

### 3. (Optional) Place your exported `history.csv`

If Chrome is open or the SQLite DB is locked, export your history manually using a Chrome extension like [Export Chrome History](https://chrome.google.com/webstore/detail/export-chrome-history/) and place the CSV in the project folder.

---

## ▶️ Usage

Run the pipeline **in order**:

```bash
# Step 1 — Extract browser history
python extract_history.py

# Step 2 — Engineer features
python preprocess.py

# Step 3 — Train the ML model
python train_model.py

# Step 4 — Launch the dashboard
streamlit run app.py
```

The dashboard will open automatically at `http://localhost:8501`

---

## 📊 Dashboard Preview

> Dark cybersecurity theme with live risk scoring and behavior analytics.

**Dashboard includes:**
- 🟢 / 🔴 Threat status banner (Normal / Suspicious alert)
- 📋 User activity log table with color-coded suspicious rows
- 🌐 Domain visit frequency bar chart
- 🕐 Hourly activity area chart
- 🎯 Normal vs Suspicious pie chart
- 📈 Risk score distribution histogram
- 📅 Risk intelligence timeline scatter plot

---

## 🔐 Cybersecurity Context

| Pattern | Possible Threat |
|---|---|
| High domain frequency | Automated scraping / bot activity |
| Burst visits (< 5s gap) | Script-driven browsing |
| Late night access | Account compromise / insider threat |
| Search storms | Credential stuffing reconnaissance |

This system is inspired by **User Behavior Analytics (UBA)** concepts used in enterprise SIEM tools like Splunk and Microsoft Sentinel.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| `sqlite3` | Read Chrome's raw History database |
| `pandas` | Data manipulation and feature engineering |
| `scikit-learn` | ML model training and evaluation |
| `streamlit` | Interactive web dashboard |
| `plotly` | Interactive charts and visualizations |

---

## ⚙️ Compatibility

| Platform | Chrome DB Path |
|---|---|
| Windows | `%LOCALAPPDATA%\Google\Chrome\User Data\Default\History` |
| macOS | `~/Library/Application Support/Google/Chrome/Default/History` |
| Linux | `~/.config/google-chrome/Default/History` |

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

## 🙋‍♀️ Author

Made with 🛡️ for cybersecurity education and research.

> _UALRIS — User Activity Log Risk Intelligence System_  
> For authorized security monitoring only.
