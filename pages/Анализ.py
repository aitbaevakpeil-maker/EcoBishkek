import streamlit as st
import runpy

from pathlib import Path
from utils.style import apply_style

st.set_page_config(
    page_title="Анализ | EcoBishkek",
    page_icon="📊",
    layout="wide"
)

apply_style()

st.title("📊 Анализ качества воздуха")

st.write(
    "Исследование исторических данных "
    "качества воздуха города Бишкек."
)

st.divider()

SECTIONS = (
    Path(__file__).resolve().parent.parent
    / "sections"
)

tabs = st.tabs(
    [
        "Статистический анализ",
        "Корреляционный анализ",
        "Временные ряды",
        "Взаимосвязь загрязнения и погоды"
    ],
    key="analysis_tabs",
    on_change="rerun"
)

files = [
    "statistics_page.py",
    "correlation_page.py",
    "time_series_page.py",
    "weather_impact_page.py"
]

for tab, file in zip(tabs, files):

    if tab.open:

        with tab:

            runpy.run_path(
                str(SECTIONS / file)
            )