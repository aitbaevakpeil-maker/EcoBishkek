
def get_aqi_category(aqi):

    if aqi <= 50:
        return "Хорошее", "#00E400"

    elif aqi <= 100:
        return "Умеренное", "#FFFF00"

    elif aqi <= 150:
        return "Вредное для чувствительных групп", "#FF7E00"

    elif aqi <= 200:
        return "Вредное", "#FF0000"

    elif aqi <= 300:
        return "Очень вредное", "#8F3F97"

    else:
        return "Опасное", "#7E0023"
