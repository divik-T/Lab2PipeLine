# Lab2PipeLine

Лабораторная работа 2: модель прогноза месячной стоимости аренды квартиры.
Вариант 23.  

**Целевая переменная:** `rent_rub` — стоимость аренды в месяц, ₽.  
**Метрики:** R², MAE, RMSE.

## Окружение

- Python **3.13.2**
- зависимости: `requirements.txt`

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Jupyter запускайте **из корня проекта**, чтобы работал `import modules...`:

```bash
jupyter lab
```

Ноутбуки также добавляют корень проекта в `sys.path`, поэтому их можно запускать
из папки `notebooks/`.

## Порядок запуска

1. **`notebooks/01_preparation.ipynb`**
   - читает `data/raw/rent_v23.csv`;
   - сразу отделяет тест в `data/interim/rent_v23_test_raw.csv`
   - делит данные на train/validation/test 60/20/20
   - проводит аудит, визуализацию, очистку и feature engineering;
   - сохраняет `data/processed/train.csv`, `data/processed/val.csv` и `models/preprocessor.joblib`.

2. **`notebooks/02_modeling.ipynb`**
   - обучает несколько моделей
   - сравнивает их на validation по RMSE;
   - анализирует остатки и важность признаков;
   - сохраняет лучшую модель в `models/best_model.joblib`.

3. **`inference.py`** — предсказание на сыром тесте:

```bash
python inference.py --test_path data/interim/rent_v23_test_raw.csv
```

Скрипт сохраняет рядом с тестовым файлом:

- `rent_v23_test_raw_predicts.csv` — исходный тест + колонка `predict`;
- `rent_v23_test_raw_metrics.txt` — одна строка `R2=...|MAE=...|RMSE=...`.

## Результаты

Выбранная модель — **Ridge(alpha=100)** внутри полного `Pipeline`
(`RentCleaner → ColumnTransformer → Ridge`, цель логарифмируется
через `log1p`).

| Выборка | R² | MAE, ₽ | RMSE, ₽ |
|---|---:|---:|---:|
| validation (20%) | 0.80 | 3 387 | 5 963 |
| test (сырой, 20%) | 0.8374 | 3 357.53 | 5 209.10 |

Тест не использовался ни для обучения, ни для выбора модели. Он применяется
только в `inference.py` для финальной оценки.

## Структура

```
Lab2PipeLine/
├── README.md
├── requirements.txt
├── inference.py                 # инференс на сыром тесте
├── notebooks/
│   ├── 01_preparation.ipynb     # загрузка, split, аудит, очистка, признаки
│   ├── 02_modeling.ipynb        # baseline, модели, метрики, остатки
│   └── archive/                 # черновые ноутбуки, не входят в порядок запуска
├── data/
│   ├── raw/                     # исходный rent_v23.csv
│   ├── interim/                 # сырая тестовая выборка
│   └── processed/               # train.csv, val.csv
├── models/
│   ├── best_model.joblib        # полный Pipeline: очистка + предобработка + модель
│   └── preprocessor.joblib      # ColumnTransformer, обученный на train
├── modules/
│   ├── __init__.py
│   ├── data.py                  # пути, чтение, split, target
│   ├── transformers.py          # RentCleaner и нормализация районов
│   └── pipeline.py              # ColumnTransformer и build_model
├── reports/figures/             # графики из ноутбуков
└── tests/
```

