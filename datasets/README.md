# Реальные датасеты

Эта папка предназначена для реальных открытых источников, используемых в дипломной работе. Сами архивы не включены в репозиторий по умолчанию, потому что часть источников имеет размер от гигабайтов до десятков гигабайт. Для воспроизводимости добавлен реестр `dataset_sources.csv` и загрузчик `scripts/download_datasets.py`.

## Источники

1. **UAV-SEAD**  
   Основной источник реальных flight logs БПЛА. Источник: Hugging Face dataset `aykutkabaoglu/uav-flight-anomaly-dataset`, DOI `10.57967/hf/7772`, лицензия CC BY 4.0. Ожидаемая папка: `datasets/raw/uav_sead`.

2. **pNEUMA**  
   Источник реальных траекторий наземных транспортных средств, интерпретируемых как движущаяся посадочная платформа. Источник: Zenodo `10.5281/zenodo.10491409`. Полный архив около 15.8 GB. Ожидаемая папка: `datasets/raw/pneuma`.

3. **Drone tracking datasets by Cenek Albl**  
   Альтернативный источник реальной 3D ground-truth траектории дрона. Источник: GitHub `CenekAlbl/drone-tracking-datasets`. Ожидаемая папка: `datasets/raw/drone_tracking`.

4. **Sheffield UAV Flights Dataset**  
   Дополнительный источник для обоснования посадочного сценария, особенно если данные представлены видео и аннотациями, а не готовой числовой траекторией. Источник: University of Sheffield ORDA, DOI `10.15131/shef.data.25712577.v1`. Ожидаемая папка: `datasets/raw/sheffield_uav`.

## Загрузка

Показать источники:

```bash
cd /Users/bogdan/Documents/New\ project\ 2/uav_trajectory_desktop
./.venv/bin/python scripts/download_datasets.py --list
```

Скачать конкретный источник:

```bash
./.venv/bin/python scripts/download_datasets.py --dataset drone_tracking
./.venv/bin/python scripts/download_datasets.py --dataset pneuma
```

Для `pneuma` загрузчик скачивает большой архив Zenodo. Перед запуском проверьте свободное место на диске.

