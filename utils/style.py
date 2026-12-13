
import streamlit as st
import base64

from pathlib import Path


def apply_style():

    image_path = (
        Path(__file__).resolve().parent.parent
        / "assets"
        / "background.jpg"
    )

    if not image_path.exists():
        return

    encoded_image = base64.b64encode(
        image_path.read_bytes()
    ).decode()

    st.markdown(
        f"""
        <style>

        /* Основной фон приложения */
        .stApp {{
            background-image:
                linear-gradient(
                    rgba(255, 255, 255, 0.12),
                    rgba(255, 255, 255, 0.12)
                ),
                url("data:image/jpeg;base64,{encoded_image}");

            background-size: cover;
            background-position: center;
            background-attachment: fixed;
            background-repeat: no-repeat;
        }}

        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {{
            background: transparent;
        }}

        /* Основная область содержимого */
        .block-container {{
            background-color: rgba(255, 255, 255, 0.78);
            backdrop-filter: blur(3px);

            border: 1px solid rgba(255, 255, 255, 0.65);
            border-radius: 24px;

            padding: 35px;
            margin-top: 75px;
            margin-bottom: 30px;

            width: calc(100% - 48px);
            max-width: 1400px;

            box-shadow: 0 8px 35px rgba(0, 0, 0, 0.12);
        }}

        /* Верхняя панель */
        [data-testid="stHeader"] {{
            background: transparent;
        }}

        /* Боковое меню */
        [data-testid="stSidebar"] {{
            background-color: rgba(235, 246, 240, 0.88);
            backdrop-filter: blur(12px);

            border-right: 1px solid rgba(255, 255, 255, 0.6);
            box-shadow: 3px 0 15px rgba(0, 0, 0, 0.08);
        }}

        /* Пункты бокового меню */
        [data-testid="stSidebarNav"] a {{
            border-radius: 10px;
            margin: 3px 0;
            transition: background-color 0.2s;
        }}

        [data-testid="stSidebarNav"] a:hover {{
            background-color: rgba(22, 131, 107, 0.15);
        }}

        [data-testid="stSidebarNav"] a[aria-current="page"] {{
            background-color: rgba(22, 131, 107, 0.22);
            font-weight: 600;
        }}

        /* Главный заголовок */
        h1 {{
            color: #103D30 !important;
            font-weight: 800 !important;
        }}

        /* Подзаголовки */
        h2, h3 {{
            color: #173F35 !important;
            font-weight: 650 !important;
        }}

        /* Карточки показателей */
        [data-testid="stMetric"] {{
            background-color: rgba(255, 255, 255, 0.94);

            border: 1px solid rgba(22, 131, 107, 0.18);
            border-radius: 18px;

            padding: 20px;

            box-shadow: 0 5px 18px rgba(0, 0, 0, 0.08);

            transition: transform 0.25s,
                        box-shadow 0.25s;
        }}

        [data-testid="stMetric"]:hover {{
            transform: translateY(-3px);
            box-shadow: 0 8px 22px rgba(0, 0, 0, 0.12);
        }}

        /* Значения показателей */
        [data-testid="stMetricValue"] {{
            color: #12634F;
            font-weight: 700;
        }}

        /* Названия показателей */
        [data-testid="stMetricLabel"] {{
            color: #294B41;
            font-weight: 500;
        }}

        /* Кнопки */
        .stButton > button,
        .stDownloadButton > button,
        .stFormSubmitButton > button {{
            background: linear-gradient(
                135deg,
                #16836B,
                #0F6654
            );

            color: white;

            border: none;
            border-radius: 12px;

            padding: 10px 22px;

            font-weight: 600;

            box-shadow: 0 3px 10px rgba(22, 131, 107, 0.20);

            transition: all 0.2s ease;
        }}

        /* Эффект наведения на кнопки */
        .stButton > button:not(:disabled):hover,
        .stDownloadButton > button:not(:disabled):hover,
        .stFormSubmitButton > button:not(:disabled):hover {{
            background: linear-gradient(
                135deg,
                #0D6853,
                #084C3D
            );

            color: white;

            transform: translateY(-2px);

            box-shadow: 0 6px 15px rgba(22, 131, 107, 0.3);
        }}

        /* Неактивные кнопки */
        .stButton > button:disabled,
        .stFormSubmitButton > button:disabled {{
            opacity: 0.5;
            cursor: not-allowed;
        }}

        /* Графики */
        [data-testid="stPlotlyChart"],
        [data-testid="stVegaLiteChart"] {{
            background-color: rgba(255, 255, 255, 0.97);

            border: 1px solid rgba(22, 131, 107, 0.12);
            border-radius: 18px;

            padding: 15px;

            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.08);
        }}

        /* Таблицы */
        [data-testid="stDataFrame"] {{
            background-color: #FFFFFF;

            border-radius: 12px;
            overflow: hidden;

            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.07);
        }}

        /* Формы */
        [data-testid="stForm"] {{
            background-color: rgba(255, 255, 255, 0.91);

            border: 1px solid rgba(22, 131, 107, 0.20);
            border-radius: 18px;

            padding: 24px;

            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.06);
        }}

        /* Поля ввода */
        [data-baseweb="input"],
        [data-baseweb="select"],
        [data-baseweb="textarea"] {{
            background-color: rgba(255, 255, 255, 0.95);
            border-radius: 10px;
        }}

        /* Раскрывающиеся блоки */
        [data-testid="stExpander"] {{
            background-color: rgba(255, 255, 255, 0.87);

            border-radius: 12px;
        }}

        /* Разделители */
        hr {{
            border-color: rgba(22, 131, 107, 0.25);
            margin-top: 25px;
            margin-bottom: 25px;
        }}

        /* Адаптация под небольшие экраны */
        @media (max-width: 768px) {{

            .block-container {{
                width: calc(100% - 20px);
                padding: 16px;
                margin-top: 65px;
                border-radius: 16px;
            }}

            [data-testid="stMetric"] {{
                padding: 12px;
            }}

        }}

        </style>
        """,
        unsafe_allow_html=True
    )
