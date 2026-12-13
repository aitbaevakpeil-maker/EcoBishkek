
import requests
import streamlit as st

API_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"


@st.cache_data(ttl=600)
def get_air_quality():

    params = {
        "latitude": 42.87,
        "longitude": 74.59,
        "current": (
            "us_aqi,european_aqi,pm2_5,pm10,"
            "carbon_monoxide,nitrogen_dioxide,"
            "sulphur_dioxide,ozone"
        ),
        "timezone": "Asia/Bishkek"
    }

    response = requests.get(
        API_URL,
        params=params,
        timeout=15
    )

    response.raise_for_status()

    return response.json()

@st.cache_data(ttl=600)
def get_iqair_quality():

    url = "https://api.airvisual.com/v2/nearest_city"

    params = {
        "lat": 42.87,
        "lon": 74.59,
        "key": st.secrets["IQAIR_API_KEY"]
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=15
        )

        response.raise_for_status()
        result = response.json()

    except requests.exceptions.RequestException:
        raise ValueError("Ошибка подключения к IQAir")

    if result["status"] != "success":
        raise ValueError("IQAir не предоставил данные")

    data = result["data"]

    if data["city"].strip().lower() != "bishkek":
        raise ValueError("API вернул данные другого города")

    return data
