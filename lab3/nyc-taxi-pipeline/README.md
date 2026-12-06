# NYC Taxi: модульный пайплайн данных + DVC

Предобработка из ноутбуков (ЛР №1–2) вынесена в воспроизводимые скрипты; тяжёлые данные версионируются DVC и не хранятся в Git.

```
params.yaml            # все параметры (единый источник истины)
dvc.yaml               # граф стадий: download -> clean -> features -> validate
src/                   # production-код (чистые функции + тонкие main())
tests/                 # юнит-тесты на синтетических данных
data/ metrics/         # артефакты: данные под DVC, метрики в Git
```

## Быстрый старт
```bash
pip install -r requirements.txt
python -m pytest -q          # юнит-тесты
dvc repro                    # весь пайплайн (кэширует неизменившиеся стадии)
dvc dag                      # граф зависимостей
dvc metrics show             # метрики стадий
dvc push / dvc pull          # обмен данными через remote
```

## Непрерывная интеграция (ЛР №5)

GitHub Actions workflow `../../.github/workflows/ci.yml` запускается при каждом `push` и `pull_request`:

* Ruff проверяет Python-код в `src/`, `tests/` и API.
* `tests/test_validate.py` проверяет контракт качества данных из ЛР №2 на синтетических данных.
* `tests/test_clean.py` и `tests/test_features.py` проверяют функции очистки и построения признаков.

CI не скачивает TLC-датасет и не требует DVC remote: проверки воспроизводимы и выполняются на небольших тестовых данных. Для локального запуска тех же проверок:

```bash
pip install -r requirements-ci.txt
ruff check src tests api.py
python -m pytest -q tests/test_validate.py
python -m pytest -q tests/test_clean.py tests/test_features.py
python -m pytest -q tests/test_api.py
```

## REST API и Docker (ЛР №6)

Сервис `api.py` предоставляет `/health`, `/predict` и Swagger UI по адресу `/docs`. Тело запроса проверяется Pydantic и должно содержать признаки, доступные в момент заказа; длительность, целевая метка и денежные признаки не принимаются. Ответ содержит предсказанный класс, вероятность длительной поездки и порог, выбранный при обучении.

Перед запуском разместите артефакты обучения ЛР №4 в `models/baseline.joblib` и `metrics/train.json`. Модель должна быть обучена с `scikit-learn==1.6.1`, как указано в `requirements-api.txt`. Артефакты монтируются в контейнер только для чтения; если модель или порог отсутствуют/некорректны, приложение завершит запуск с явной ошибкой.

Из каталога `lab3/nyc-taxi-pipeline` запустите:

```bash
docker compose up --build
```

Проверка готовности: `http://localhost:8000/health`; интерактивная документация и форма для запроса: `http://localhost:8000/docs`.

## Правила работы
* Код, `params.yaml`, `dvc.yaml`, `dvc.lock`, `*.dvc`, `metrics/` — в Git.
* Данные (`data/**`) — только в DVC-кэше и remote.
* Чтобы получить версию данных: `git checkout <тег> && dvc checkout`.
