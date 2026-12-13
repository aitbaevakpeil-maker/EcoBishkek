import streamlit as st
import pandas as pd
import requests
import plotly.graph_objects as go

from utils.style import apply_style
from utils.labels import INDICATOR_NAMES
from utils.api import get_air_quality, get_iqair_quality
from utils.air_quality import get_aqi_category


st.set_page_config(
    page_title="Мониторинг | EcoBishkek",
    page_icon="🌍",
    layout="wide"
)

apply_style()

st.title("🌍 Мониторинг качества воздуха")

st.write(
    "Текущие показатели загрязнения "
    "атмосферного воздуха города Бишкек."
)


# ==========================================
# ОБНОВЛЕНИЕ ДАННЫХ
# ==========================================

if st.button("🔄 Обновить данные"):

    get_air_quality.clear()
    get_iqair_quality.clear()


# ==========================================
# ДАННЫЕ IQAIR
# ==========================================

st.header("Текущее качество воздуха — IQAir")

try:

    iqair = get_iqair_quality()

    pollution = iqair["current"]["pollution"]

    iqair_aqi = pollution["aqius"]

    category, color = get_aqi_category(iqair_aqi)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Город",
        "Бишкек"
    )

    col2.metric(
        INDICATOR_NAMES["us_aqi"],
        iqair_aqi
    )

    col3.metric(
        "Китайский индекс (Chinese AQI)",
        pollution["aqicn"]
    )

    # Категория качества воздуха

    st.markdown(
        f"""
        <div style="
            background-color:{color};
            color:{"white" if iqair_aqi > 200 else "black"};
            padding:20px;
            border-radius:12px;
            text-align:center;
            font-size:24px;
            font-weight:bold;
        ">
            {category}
        </div>
        """,
        unsafe_allow_html=True
    )

    # Время обновления

    update_time = pd.to_datetime(
        pollution["ts"],
        utc=True
    ).tz_convert("Asia/Bishkek")

    st.caption(
        f"Источник: IQAir | "
        f"Обновлено: {update_time:%d.%m.%Y %H:%M}"
    )

    # Индикатор качества воздуха

    fig_iqair = go.Figure(
        go.Indicator(

            mode="gauge+number",

            value=iqair_aqi,

            title={
                "text": (
                    "Американский индекс качества "
                    "воздуха (IQAir)"
                )
            },

            gauge={

                "axis": {
                    "range": [0, max(500, iqair_aqi)]
                },

                "bar": {
                    "color": "#17332D"
                },

                "steps": [

                    {
                        "range": [0, 50],
                        "color": "#00E400"
                    },

                    {
                        "range": [50, 100],
                        "color": "#FFFF00"
                    },

                    {
                        "range": [100, 150],
                        "color": "#FF7E00"
                    },

                    {
                        "range": [150, 200],
                        "color": "#FF0000"
                    },

                    {
                        "range": [200, 300],
                        "color": "#8F3F97"
                    },

                    {
                        "range": [
                            300,
                            max(500, iqair_aqi)
                        ],

                        "color": "#7E0023"
                    }

                ]
            }
        )
    )

    fig_iqair.update_layout(
        height=350
    )

    st.plotly_chart(
        fig_iqair,
        width="stretch"
    )

except Exception:

    st.warning(
        "Данные IQAir временно недоступны. "
        "Проверьте API-ключ и подключение."
    )


st.divider()


# ==========================================
# КОНЦЕНТРАЦИЯ ЗАГРЯЗНЯЮЩИХ ВЕЩЕСТВ
# ==========================================

st.header("Концентрация загрязняющих веществ")

try:

    with st.spinner("Получение данных..."):

        data = get_air_quality()

    current = data["current"]

    pollutant_keys = [

        "pm2_5",

        "pm10",

        "carbon_monoxide",

        "nitrogen_dioxide",

        "sulphur_dioxide",

        "ozone"

    ]

    pollutants = pd.DataFrame({

        "Показатель": [

            INDICATOR_NAMES[key].replace(
                " (мкг/м³)", ""
            )

            for key in pollutant_keys

        ],

        "Концентрация": [

            current.get(key)

            for key in pollutant_keys

        ],

        "Единица измерения": [
            "мкг/м³"
        ] * len(pollutant_keys)

    })

    st.dataframe(

        pollutants,

        width="stretch",

        hide_index=True

    )

    st.caption(
        "Время актуальности данных: "
        + current["time"].replace("T", " ")
        + " (Бишкек)"
    )

    st.info(
        "Источник: Open-Meteo Air Quality API, "
        "Copernicus Atmosphere Monitoring "
        "Service (CAMS). "
        "Концентрации являются модельными "
        "оценками, а не прямыми измерениями "
        "физических датчиков."
    )

except requests.exceptions.Timeout:

    st.warning(
        "Превышено время ожидания ответа Open-Meteo."
    )

except requests.exceptions.RequestException:

    st.warning(
        "Не удалось подключиться к Open-Meteo."
    )

except (KeyError, TypeError, ValueError):

    st.warning(
        "Получены некорректные данные от Open-Meteo."
    )


st.divider()


# ==========================================
# ШКАЛА КАЧЕСТВА ВОЗДУХА
# ==========================================

st.header("Шкала качества воздуха")

scale = pd.DataFrame({

    INDICATOR_NAMES["us_aqi"]: [

        "0–50",

        "51–100",

        "101–150",

        "151–200",

        "201–300",

        "301 и выше"

    ],

    "Категория": [

        "🟢 Хорошее",

        "🟡 Умеренное",

        "🟠 Вредное для чувствительных групп",

        "🔴 Вредное",

        "🟣 Очень вредное",

        "🟤 Опасное"

    ]

})

st.dataframe(

    scale,

    width="stretch",

    hide_index=True

)


st.divider()

st.caption(
    "EcoBishkek | Мониторинг качества воздуха"
)