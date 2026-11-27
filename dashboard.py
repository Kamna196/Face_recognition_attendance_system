import streamlit as st
import pandas as pd
import pickle
import os
from datetime import datetime

st.set_page_config(page_title="Face Recognition Attendance System", layout="wide")
st.title("Face Recognition Attendance System")

ATTENDANCE_FILE = "attendance.csv"
FACES_FILE = "known_faces.pkl"

# ---------- Load data ----------
if os.path.exists(FACES_FILE):
    with open(FACES_FILE, "rb") as f:
        enrolled = list(pickle.load(f).keys())
else:
    enrolled = []

if os.path.exists(ATTENDANCE_FILE):
    df = pd.read_csv(ATTENDANCE_FILE)
else:
    df = pd.DataFrame(columns=["Name", "Date", "Time"])

today = datetime.now().strftime("%Y-%m-%d")
today_df = df[df["Date"] == today]
present_today = sorted(today_df["Name"].unique())
absent_today = sorted(set(enrolled) - set(present_today))

# ---------- Summary cards ----------
c1, c2, c3 = st.columns(3)
c1.metric("Enrolled students", len(enrolled))
c2.metric("Present today", len(present_today))
c3.metric("Absent today", len(absent_today))

if st.button("Refresh"):
    st.rerun()

# ---------- Tabs ----------
tab1, tab2, tab3 = st.tabs(["Today", "All records", "Student-wise %"])

with tab1:
    left, right = st.columns(2)
    with left:
        st.subheader(f"Present ({today})")
        st.dataframe(today_df, width="stretch", hide_index=True)
    with right:
        st.subheader("Absent")
        st.dataframe(pd.DataFrame({"Name": absent_today}), width="stretch", hide_index=True)

with tab2:
    st.subheader("All attendance records")
    dates = ["All"] + sorted(df["Date"].unique(), reverse=True)
    chosen = st.selectbox("Filter by date", dates)
    view = df if chosen == "All" else df[df["Date"] == chosen]
    st.dataframe(view, width="stretch", hide_index=True)
    st.download_button("Download CSV", view.to_csv(index=False),
                       file_name="attendance_export.csv", mime="text/csv")

with tab3:
    st.subheader("Attendance percentage")
    total_days = df["Date"].nunique()
    if total_days == 0:
        st.info("No attendance records yet.")
    else:
        rows = []
        for name in enrolled:
            days = df[df["Name"] == name]["Date"].nunique()
            rows.append({"Name": name, "Days present": days,
                         "Total days": total_days,
                         "Attendance %": round(days * 100 / total_days, 1)})
        pct = pd.DataFrame(rows)
        st.dataframe(pct, width="stretch", hide_index=True)
        st.bar_chart(pct.set_index("Name")["Attendance %"])
        st.subheader("Defaulters (below 75%)")
        st.dataframe(pct[pct["Attendance %"] < 75], width="stretch", hide_index=True)