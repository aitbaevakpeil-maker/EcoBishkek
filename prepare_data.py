
from pathlib import Path
import pandas as pd

# Пути к файлам
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT = BASE_DIR / "data" / "bishkek_dataset.csv"

# Период исследования
START = "2023-12-10 00:00"
END = "2026-12-09 23:00"

# Чтение CSV-файлов Open-Meteo
def load_csv(filename):
    df = pd.read_csv(RAW_DIR / filename, skiprows=3)

    # Удаление единиц измерения из названий столбцов
    df.columns = [
        col.split(" (")[0].strip()
        for col in df.columns
    ]

    # Преобразование времени
    df["time"] = pd.to_datetime(df["time"])

    return df


# Загрузка данных загрязнения воздуха
air1 = load_csv("bishkek_2023_2024.csv")
air2 = load_csv("bishkek_2024_2025.csv")
air3 = load_csv("bishkek_2025_2026.csv")

# Объединение данных за три года
air = pd.concat([air1, air2, air3], ignore_index=True)

# Загрузка погодных данных
weather = load_csv("bishkek_weather_2023_2026.csv")

# Оставляем необходимый период
air = air[air["time"].between(START, END)]
weather = weather[weather["time"].between(START, END)]

# Проверка дубликатов
if air["time"].duplicated().any():
    raise ValueError("Дубликаты в данных загрязнения")

if weather["time"].duplicated().any():
    raise ValueError("Дубликаты в погодных данных")

# Объединение загрязнения и погоды по времени
df = pd.merge(
    air,
    weather,
    on="time",
    how="outer",
    validate="one_to_one"
)

# Сортировка по времени
df = df.sort_values("time")

# Проверка полноты временного ряда
expected_time = pd.date_range(START, END, freq="h")

df = df.set_index("time")
df = df.reindex(expected_time)
df.index.name = "time"
df = df.reset_index()

# Информация о датасете
print("\nПОДГОТОВКА ДАННЫХ ECOBISHKEK")
print("=" * 45)

print("Количество строк:", len(df))
print("Количество столбцов:", len(df.columns))
print("Начало периода:", df["time"].min())
print("Конец периода:", df["time"].max())

print("\nПропущенные значения:")
print(df.isnull().sum())

print("\nПервые 5 строк:")
print(df.head())

# Сохранение итогового датасета
df.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

print("\nДатасет успешно сохранён!")
print(OUTPUT)
