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

* Ruff проверяет Python-код в `src/` и `tests/`.
* `tests/test_validate.py` проверяет контракт качества данных из ЛР №2 на синтетических данных.
* `tests/test_clean.py` и `tests/test_features.py` проверяют функции очистки и построения признаков.

CI не скачивает TLC-датасет и не требует DVC remote: проверки воспроизводимы и выполняются на небольших тестовых данных. Для локального запуска тех же проверок:

```bash
pip install -r requirements-ci.txt
ruff check src tests
python -m pytest -q tests/test_validate.py
python -m pytest -q tests/test_clean.py tests/test_features.py
```

## Правила работы
* Код, `params.yaml`, `dvc.yaml`, `dvc.lock`, `*.dvc`, `metrics/` — в Git.
* Данные (`data/**`) — только в DVC-кэше и remote.
* Чтобы получить версию данных: `git checkout <тег> && dvc checkout`.
