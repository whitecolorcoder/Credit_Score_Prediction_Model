# Модель оценки кредитного риска

Учебный проект по оценке риска серьёзной просрочки: LightGBM-модель, общий конвейер подготовки данных и API на FastAPI.

## Возможности

- EDA и обучение на CSV с 150 000 записями.
- Подготовка 20 признаков в [`src/features.py`](src/features.py). Этот же код используется ноутбуком и API.
- Оценка на отложенной выборке с ROC-AUC, PR-AUC и метриками triage.
- FastAPI endpoints: `GET /` для проверки сервиса и `POST /score` для оценки заявки.
- Docker-образ и автоматический запуск тестов через GitHub Actions.

## Результаты

Получены при стратифицированном разбиении 80/20 и `random_state=42`. Пороги автоматического решения: `0.25` и `0.75`.

| Метрика | Значение |
|---|---:|
| ROC-AUC на всей тестовой выборке | 0.8402 |
| PR-AUC на всей тестовой выборке | 0.3486 |
| Доля заявок с автоматическим решением | 77.59% |
| Accuracy на автоматически решённых заявках | 92.46% |
| Precision дефолта на автоматически решённых заявках | 39.04% |
| Recall дефолта на автоматически решённых заявках | 65.50% |

Accuracy относится только к заявкам, не отправленным на ручную проверку. Она не заменяет precision и recall класса дефолта: precision невысокий. Метрики выводятся обучающим ноутбуком и могут измениться при смене данных или параметров.

## Запуск API

Требуется Python 3.10 или новее. Команды для PowerShell из корня репозитория:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
uvicorn src.app:app --reload --port 8000
```

Интерактивная документация, где можно отправить тестовый запрос: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). Публичного demo-сервера нет; API запускается локально или в Docker.

Запуск в Docker:

```powershell
docker build -t credit-score-api .
docker run --rm -p 8000:8000 credit-score-api
```

После запуска открой [http://localhost:8000/docs](http://localhost:8000/docs).

## Пример запроса

В Swagger UI открой `POST /score` и отправь:

```json
{
  "age": 45,
  "MonthlyIncome": 5400,
  "DebtRatio": 0.32,
  "RevolvingUtilizationOfUnsecuredLines": 0.45,
  "NumberOfOpenCreditLinesAndLoans": 6,
  "NumberOfTime30-59DaysPastDueNotWorse": 0,
  "NumberOfTime60-89DaysPastDueNotWorse": 0,
  "NumberOfTimes90DaysLate": 0,
  "NumberRealEstateLoansOrLines": 1,
  "NumberOfDependents": 2
}
```

Ответ включает вероятность дефолта, решение (`APPROVE`, `MANUAL_REVIEW` или `REJECT`), применённые пороги и пять глобальных важностей признаков. Важности относятся к модели в целом, а не объясняют конкретный прогноз. `MonthlyIncome` и `NumberOfDependents` можно не передавать.

## Повторное обучение

Установи зависимости ноутбука:

```powershell
python -m pip install -r requirements-train.txt
```

Открой и выполни все ячейки [`src/Training Pipeline/credit_analysis_pipeline.ipynb`](src/Training%20Pipeline/credit_analysis_pipeline.ipynb) из корня проекта. Ноутбук строит train/test split, обучает pipeline, выводит метрики и сохраняет модель в `model/model.pkl`.

Схема признаков реализована в `src/features.py`. При её изменении обновляй эту функцию и тесты, чтобы обучение и API не разошлись.

## Структура проекта

```text
data/credit_data.csv                     исходные данные
model/model.pkl                          обученный pipeline
src/app.py                               FastAPI-приложение
src/features.py                          общая подготовка признаков
src/Training Pipeline/credit_analysis_pipeline.ipynb
tests/                                   unit- и API-тесты
.github/workflows/tests.yml              CI
Dockerfile                               сборка контейнера
requirements.txt                         зависимости API и тестов
requirements-train.txt                   зависимости ноутбука
```

