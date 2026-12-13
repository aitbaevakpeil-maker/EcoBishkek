from pathlib import Path
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "bishkek_dataset.csv"


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)

    df["time"] = pd.to_datetime(df["time"])

    return df