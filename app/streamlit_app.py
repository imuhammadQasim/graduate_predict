import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="GraduPredict", page_icon="🎓")
st.title("GraduPredict")

try:
    status = requests.get(f"{API_URL}/health", timeout=3).json()["status"]
    st.success(f"API: {status}")
except requests.RequestException:
    st.error(f"API not reachable at {API_URL}")
