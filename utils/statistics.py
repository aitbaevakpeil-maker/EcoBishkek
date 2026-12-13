
import pandas as pd


def calculate_statistics(series):

    # Удаление пропущенных значений
    series = series.dropna()

    if series.empty:
        raise ValueError("Нет данных для анализа")

    # Вычисление моды
    modes = series.mode()

    mode_value = ", ".join(
        str(round(value, 2))
        for value in modes
    )

    # Вычисление квартилей
    q1 = series.quantile(0.25)
    q2 = series.quantile(0.50)
    q3 = series.quantile(0.75)

    # Статистические характеристики
    result = {
        "Количество наблюдений": len(series),
        "Среднее арифметическое": series.mean(),
        "Медиана": series.median(),
        "Мода": mode_value,
        "Дисперсия": series.var(ddof=0),
        "Стандартное отклонение": series.std(ddof=0),
        "Минимум": series.min(),
        "Максимум": series.max(),
        "Размах": series.max() - series.min(),
        "Первый квартиль (Q1)": q1,
        "Второй квартиль (Q2)": q2,
        "Третий квартиль (Q3)": q3,
        "Межквартильный размах (IQR)": q3 - q1
    }

    return result
