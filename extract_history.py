# extract_history.py
# =====================================================================
# CYBERSECURITY NOTE:
# Browser history reveals user patterns. This script reads Chrome's
# SQLite History database to extract raw browsing logs for ML analysis.
# Unusual access patterns may indicate account compromise or bot activity.
# =====================================================================

import sqlite3
import pandas as pd
import os
import sys
import shutil

def extract_from_sqlite():
    """
    Try to extract directly from Chrome's SQLite database.
    Chrome stores history in a SQLite DB at:
    Windows: C:/Users/<USER>/AppData/Local/Google/Chrome/User Data/Default/History
    """
    possible_paths = [
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\User Data\Default\History"),
        os.path.expanduser("~/Library/Application Support/Google/Chrome/Default/History"),
        os.path.expanduser("~/.config/google-chrome/Default/History"),
    ]

    chrome_db_path = None
    for path in possible_paths:
        if os.path.exists(path):
            chrome_db_path = path
            break

    if not chrome_db_path:
        print("❌ Chrome SQLite DB not found at default paths.")
        print("   Skipping SQLite extraction. Using history.csv if it exists.")
        return False

    # Copy DB to avoid lock issues (Chrome may have it open)
    temp_db = "chrome_history_temp.db"
    try:
        shutil.copy2(chrome_db_path, temp_db)
        print(f"✅ Copied Chrome DB from: {chrome_db_path}")
    except Exception as e:
        print(f"⚠️ Could not copy Chrome DB: {e}")
        print("   Close Chrome and try again, OR use your exported history.csv directly.")
        return False

    conn = sqlite3.connect(temp_db)
    cursor = conn.cursor()

    query = """
        SELECT
            urls.id,
            urls.url,
            urls.title,
            urls.visit_count,
            datetime(visits.visit_time/1000000 - 11644473600, 'unixepoch', 'localtime') AS visit_datetime
        FROM urls
        JOIN visits ON urls.id = visits.url
        ORDER BY visits.visit_time DESC
        LIMIT 5000;
    """

    cursor.execute(query)
    rows = cursor.fetchall()
    conn.close()
    os.remove(temp_db)

    df = pd.DataFrame(rows, columns=["id", "url", "title", "visit_count", "visit_datetime"])
    df["visit_datetime"] = pd.to_datetime(df["visit_datetime"])
    df["date"] = df["visit_datetime"].dt.strftime("%m/%d/%Y")
    df["time"] = df["visit_datetime"].dt.strftime("%H:%M:%S")
    df = df.drop(columns=["visit_datetime"])

    df.to_csv("history.csv", index=False)
    print(f"✅ Extracted {len(df)} records → saved to history.csv")
    return True


def load_exported_csv():
    """
    Load manually exported history.csv (as user already has it).
    Supports common export formats.
    """
    if not os.path.exists("history.csv"):
        print("❌ history.csv not found in current directory.")
        print("   Please place your exported history.csv here and run again.")
        sys.exit(1)

    df = pd.read_csv("history.csv")
    print(f"✅ Loaded history.csv with {len(df)} rows and columns: {list(df.columns)}")

    # Normalize column names to lowercase + strip spaces
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    print(f"   Normalized columns: {list(df.columns)}")

    df.to_csv("history.csv", index=False)
    print("✅ history.csv normalized and saved.")


if __name__ == "__main__":
    print("=" * 55)
    print("   Browser History Extractor")
    print("=" * 55)

    extracted = extract_from_sqlite()

    if not extracted:
        print("\n📂 Falling back to manually exported history.csv...")
        load_exported_csv()

    print("\n✅ Step 1 Complete: history.csv is ready.")
    print("   Next → run: python preprocess.py")