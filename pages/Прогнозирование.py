import streamlit as st
import runpy

from pathlib import Path
from utils.style import apply_style

st.set_page_config(
    page_title="Прогнозирование | EcoBishkek",
    page_icon="🔮",
    layout="wide"
)

apply_style()

st.title("🔮 Прогнозирование качества воздуха")

st.write(
    "Прогнозирование загрязнения воздуха "
    "и просмотр сохранённых результатов."
)

st.divider()

SECTIONS = (
    Path(__file__).resolve().parent.parent
    / "sections"
)

tabs = st.tabs(
    [
        "Экстраполяция",
        "ARIMA и наивный прогноз",
        "История прогнозов"
    ],
    key="forecasting_tabs",
    on_change="rerun"
)

files = [
    "extrapolation_page.py",
    "forecasting_page.py",
    "forecast_history_page.py"
]

for tab, file in zip(tabs, files):

    if tab.open:

        with tab:

            runpy.run_path(
                str(SECTIONS / file)
            )