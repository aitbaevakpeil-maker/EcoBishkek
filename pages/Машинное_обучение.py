import streamlit as st
import runpy

from pathlib import Path
from utils.style import apply_style

st.set_page_config(
    page_title="Машинное обучение | EcoBishkek",
    page_icon="🧠",
    layout="wide"
)

apply_style()

st.title("🧠 Модели машинного обучения")

st.write(
    "Исследование качества воздуха с помощью "
    "алгоритмов обучения с учителем и без учителя."
)

st.divider()

SECTIONS = (
    Path(__file__).resolve().parent.parent
    / "sections"
)

tabs = st.tabs(
    [
        "Линейная регрессия",
        "Логистическая регрессия",
        "Классификация",
        "Кластеризация"
    ],
    key="machine_learning_tabs",
    on_change="rerun"
)

files = [
    "regression_page.py",
    "logistic_page.py",
    "classification_page.py",
    "clustering_page.py"
]

for tab, file in zip(tabs, files):

    if tab.open:

        with tab:

            runpy.run_path(
                str(SECTIONS / file)
            )