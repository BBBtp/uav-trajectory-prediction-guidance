from __future__ import annotations


PARAMETER_LABELS = {
    "regression_window": "Длина окна линейной регрессии, точек",
    "prediction_horizon": "Горизонт прогнозирования, шагов",
    "dt": "Шаг дискретизации dt, с",
    "max_speed": "Максимальная скорость, м/с",
    "max_acceleration": "Максимальное ускорение, м/с²",
    "max_yaw_rate": "Максимальная скорость рыскания, град/с",
    "max_pitch_rate": "Максимальная скорость тангажа, град/с",
    "k_azimuth": "Коэффициент ошибки азимута k_azimuth",
    "k_elevation": "Коэффициент ошибки угла возвышения k_elevation",
    "n_azimuth": "Коэффициент скорости ЛВ по азимуту n_azimuth",
    "n_elevation": "Коэффициент скорости ЛВ по углу возвышения n_elevation",
    "tracking_sector_azimuth": "Сектор сопровождения по азимуту, град",
    "tracking_sector_elevation": "Сектор сопровождения по углу возвышения, град",
}


FEATURE_LABELS = {
    "mean_speed": "Средняя скорость",
    "max_speed": "Максимальная скорость",
    "min_speed": "Минимальная скорость",
    "std_speed": "Разброс скорости",
    "mean_acceleration": "Среднее ускорение",
    "max_acceleration": "Максимальное ускорение",
    "std_acceleration": "Разброс ускорения",
    "mean_heading_rate": "Средняя скорость изменения курса",
    "max_heading_rate": "Максимальная скорость изменения курса",
    "std_heading_rate": "Разброс скорости изменения курса",
    "mean_vertical_rate": "Средняя вертикальная скорость",
    "max_vertical_rate": "Максимальная вертикальная скорость",
    "altitude_change": "Изменение высоты",
    "trajectory_smoothness": "Плавность траектории",
    "maneuverability_index": "Индекс маневренности",
}


RESULT_LABELS = {
    "time": "Время, с",
    "uav_x": "БПЛА X, м",
    "uav_y": "БПЛА Y, м",
    "uav_z": "БПЛА Z, м",
    "platform_x": "Платформа X, м",
    "platform_y": "Платформа Y, м",
    "platform_z": "Платформа Z, м",
    "measured_rel_x": "Относительное X, м",
    "measured_rel_y": "Относительное Y, м",
    "measured_rel_z": "Относительное Z, м",
    "distance": "Дальность, м",
    "los_azimuth": "Азимут линии визирования, град",
    "los_elevation": "Угол возвышения линии визирования, град",
    "los_azimuth_rate": "Скорость азимута ЛВ, град/с",
    "los_elevation_rate": "Скорость угла возвышения ЛВ, град/с",
    "detected_uav_type": "Определённый тип БПЛА",
    "effective_uav_type": "Рабочий тип БПЛА",
    "candidate_uav_type": "Кандидат на смену типа",
    "candidate_count": "Число подтверждений кандидата",
    "type_status": "Статус типа",
    "type_confidence": "Оценка принадлежности к типу",
    "is_type_identification_ready": "Идентификация готова",
    "nearest_reference_id": "Ближайший эталон",
    "nearest_reference_type": "Тип ближайшего эталона",
    "reference_source_mode": "Источник эталона",
    "similarity_score": "Оценка сходства",
    "top_k_reference_ids": "Ближайшие эталоны",
    "top_k_reference_types": "Типы ближайших эталонов",
    "top_k_distances": "Расстояния до эталонов",
    "selected_regression_window": "Выбранное окно регрессии",
    "selected_prediction_horizon": "Выбранный горизонт прогноза",
    "selected_max_speed": "Выбранный предел скорости",
    "selected_max_acceleration": "Выбранный предел ускорения",
    "selected_max_yaw_rate": "Предел скорости по азимуту",
    "selected_max_pitch_rate": "Предел скорости по углу",
    "predicted_x": "Прогноз X, м",
    "predicted_y": "Прогноз Y, м",
    "predicted_z": "Прогноз Z, м",
    "predicted_path_x": "Цепочка прогноза X",
    "predicted_path_y": "Цепочка прогноза Y",
    "predicted_path_z": "Цепочка прогноза Z",
    "command_azimuth": "Командный азимут, град",
    "command_elevation": "Командный угол возвышения, град",
    "azimuth_error": "Ошибка по азимуту, град",
    "elevation_error": "Ошибка по углу, град",
    "raw_u_azimuth": "Управление азимутом до ограничения",
    "raw_u_elevation": "Управление углом до ограничения",
    "u_azimuth": "Управление азимутом",
    "u_elevation": "Управление углом возвышения",
    "is_u_azimuth_saturated": "Насыщение азимута",
    "is_u_elevation_saturated": "Насыщение угла",
    "is_tracking_available": "Сопровождение доступно",
    "tracking_loss_reason": "Причина потери сопровождения",
    "is_prediction_limited": "Прогноз ограничен",
    "is_speed_limit_violated": "Превышение скорости",
    "is_acceleration_limit_violated": "Превышение ускорения",
}


TYPE_LABELS = {
    "multirotor": "мультиротор",
    "fixed_wing": "самолетный тип",
    "high_speed": "скоростной БПЛА",
    "unknown": "неизвестно",
    "": "",
}


STATUS_LABELS = {
    "stable": "стабильно",
    "changed": "тип изменен",
    "candidate": "кандидат",
    "uncertain": "неуверенно",
    "insufficient_window": "мало данных",
    "manual_override": "ручной выбор",
}


SOURCE_MODE_LABELS = {
    "model": "обученная модель",
    "demo": "демо-эталоны",
    "real": "реальные эталоны",
    "none": "нет данных",
}


TRACKING_REASON_LABELS = {
    "none": "нет",
    "azimuth_out_of_sector": "азимут вне сектора",
    "elevation_out_of_sector": "угол вне сектора",
    "azimuth_and_elevation_out_of_sector": "азимут и угол вне сектора",
}


def type_label(value: object) -> str:
    text = str(value)
    return TYPE_LABELS.get(text, text)


def status_label(value: object) -> str:
    text = str(value)
    return STATUS_LABELS.get(text, text)


def source_mode_label(value: object) -> str:
    text = str(value)
    return SOURCE_MODE_LABELS.get(text, text)


def tracking_reason_label(value: object) -> str:
    text = str(value)
    return TRACKING_REASON_LABELS.get(text, text)


def result_column_label(value: object) -> str:
    text = str(value)
    return RESULT_LABELS.get(text, text)
