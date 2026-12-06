# Прогноз оттока клиентов телеком-компании

Версия сдачи — `v1.0.1`, основная ветка — `main`. [Репозиторий проекта](https://github.com/GeorgijNevinny/mlops_proj)

Индивидуальный учебный проект, вариант В — классическая ML-модель. Менеджер по удержанию получает оценку вероятности оттока и метку риска, чтобы выбрать клиентов для контакта. Положительный класс — `Churn = Yes`. Для защиты проекта собраны [паспорт с доказательствами](project_passport.md) и [аналитический ноутбук](notebooks/churn_analysis.ipynb).

## Данные и результат

IBM Telco Customer Churn содержит 7 043 строки. Модель использует восемь признаков: срок обслуживания (`tenure`), месячные и общие начисления (`MonthlyCharges`, `TotalCharges`), тип договора (`Contract`), интернет-услугу (`InternetService`), способ оплаты (`PaymentMethod`), техническую поддержку (`TechSupport`) и онлайн-защиту (`OnlineSecurity`). Пропуски и категории обрабатывает sklearn Pipeline, который обучается на train. Источник, SHA-256 и порядок восстановления приведены в [описании данных](data/README.md).

| F1 класса оттока | Baseline · Logistic Regression | Кандидат · Logistic Regression balanced |
|---|---:|---:|
| На пяти фолдах train (OOF) | 0,5860775323051272 | 0,6364846870838882 |
| Validation | 0,5896414342629482 | 0,6536144578313253 |
| Test | 0,5472061657032755 | 0,6102719033232629 |
| Малый eval, 16 валидных случаев | **0,40** | **0,40** |

Для учебного выпуска заранее установлена нижняя граница **OOF F1 ≥ 0,60**. Baseline с порогом вероятности 0,50 заблокирован. Кандидат прошёл gate и использует порог вероятности 0,60 для отдельного прогноза. Random Forest участвовал в сравнении. Порог кандидата выбран на тех же OOF-прогнозах, поэтому максимум F1 может быть оптимистичным. Test и eval просматривались повторно; новой независимой выборки нет. [Протокол выбора](artifacts/experiment_2_protocol.md)

При работе с кодом, проверками и документацией использовался ИИ-ассистент Codex.

## Воспроизведённые эксперименты

В отдельном клоне первого коммита `7ed8bf3938400aad3af96c067dc95880d7bb1a73` повторены обучение и регистрация. У всех четырёх запусков этот SHA записан в теге `mlflow.source.git.commit`. Исходные запуски демонстрации перечислены отдельно в паспорте. [Подтверждение воспроизводимости](artifacts/git_lineage.json)

| Модель | Run ID при воспроизведении |
|---|---|
| Baseline | `d44b2c47e58a45bea7eb62ca6ed0c9a3` |
| Итоговый кандидат | `44b013c72be4470d903382c1b684aee4` |
| Random Forest | `17c787ed856b4d4e91bde1888d2632c2` |
| Baseline с порогом 0,35 | `45b39e95c100486c87e1a264c983842f` |

## Как устроен проект

```mermaid
flowchart LR
    D[CSV IBM] --> T[sklearn Pipeline и оценка]
    T --> R[MLflow Tracking и Registry]
    R --> G[Quality gate: CLI или Airflow]
    G -->|PASS| M[Манифест выпуска]
    M --> A[FastAPI локально или в Docker]
    A --> L[Логи запросов и отложенные метки]
```

В `pipeline/` находятся обучение, регистрация, выпуск и проверки. В `dags/` — один DAG, в `app/` — FastAPI, в `tests/` — тесты pytest. Каталог `artifacts/` содержит результаты, `notebooks/` — исследование, `.github/workflows/` — CI. Проект проверен на macOS, Apple M1, ARM64, 8 ГБ RAM. Обучение использует pandas и scikit-learn, метаданные MLflow и Airflow хранятся локально в SQLite.

## Воспроизведение из чистой копии

Все команды выполняются из корня проекта. Понадобятся Python 3.11 и доступ к источнику IBM, для контейнерной части — работающий Docker. Восстановление записывает новые run ID и производные файлы в текущую копию. Сохранённые в репозитории результаты исходной демонстрации удобнее изучать отдельно.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/python -m pip check
.venv/bin/python -m pipeline.download
.venv/bin/python -m pipeline.train
.venv/bin/python -m pipeline.experiment_2
.venv/bin/python -m pipeline.register_mlflow
.venv/bin/python -m pipeline.ci_quality
.venv/bin/python -m pipeline.export_model
.venv/bin/python -m pytest -q
```

`download` проверяет SHA-256. `train` восстанавливает локальный `eval/cases-v1.jsonl` (ID, вход, ожидаемый ответ, категория), фиксирует разбиение и сравнивает исходную логистическую регрессию с лесом. В eval входят 12 обычных, 4 пограничных и 4 невалидных случая. `experiment_2` применяет фиксированный протокол к тем же данным с seed 1743. Воспроизвести графики можно после этих двух команд, выполнив ноутбук сверху вниз с ядром из `.venv`.

`register_mlflow` записывает уже обученные модели, параметры, метрики и происхождение артефактов. При совпадении отпечатка повторный запуск использует прежний run. `ci_quality` проверяет блокировку baseline и выпускает кандидата. `export_model` готовит пакет для Docker и тестов. Для просмотра эксперимента откройте `http://127.0.0.1:5000` после запуска:

```bash
.venv/bin/mlflow ui --backend-store-uri sqlite:///.mlflow/mlflow.db --host 127.0.0.1 --port 5000
```

Хранилище по умолчанию — `.mlflow/`. При переопределении `MLFLOW_TRACKING_URI` укажите тот же backend в UI. `MLFLOW_ARTIFACT_ROOT` задаёт расположение артефактов при создании эксперимента; существующий эксперимент хранит своё расположение.

## Pipeline и Airflow

Для явного выпуска используйте номер из [реестра](artifacts/mlflow_registry.json) и один новый `--run-id` для всех четырёх шагов. Пример для версии 2:

```bash
.venv/bin/python -m pipeline.release prepare  --run-id demo-unique --version 2
.venv/bin/python -m pipeline.release evaluate --run-id demo-unique --version 2
.venv/bin/python -m pipeline.release validate --run-id demo-unique --version 2
.venv/bin/python -m pipeline.release publish  --run-id demo-unique --version 2
```

`prepare` сверяет модель и входные артефакты, `evaluate` сопоставляет сохранённые метрики с MLflow, `validate` записывает PASS или FAIL. При FAIL команда завершается с ошибкой. `publish` проверяет допуск перед записью `.release/release_manifest.json`. Результаты шагов находятся в `.release/runs/`, история — в `.release/history.json`.

Airflow 2.10.5 устанавливается отдельно со своими constraints. DAG запускает те же четыре команды из основного окружения. [Инструкция для Airflow 2.10.5](https://airflow.apache.org/docs/apache-airflow/2.10.5/start.html)

```bash
python3.11 -m venv .venv-airflow
.venv-airflow/bin/python -m pip install -r requirements-airflow.txt --constraint https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.11.txt
export AIRFLOW_HOME="$PWD/.airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__EXECUTOR=SequentialExecutor
.venv-airflow/bin/airflow db migrate
.venv/bin/python -m pipeline.check_airflow
```

Последняя команда последовательно проверяет четыре DagRun по состояниям задач в SQLite. Полные логи остаются в `.airflow/scenario_logs/`. Для одного запуска используйте команду ниже с новой датой при каждом повторе. Режим `dags test` выполняет задачи локально без отдельного scheduler. Для просмотра UI в том же окружении доступна `.venv-airflow/bin/airflow standalone`; остановка — Ctrl+C. [Результаты сценариев](artifacts/airflow_checks.json)

```bash
.venv-airflow/bin/airflow dags test customer_churn_pipeline '2026-02-01T00:00:00+00:00' -c '{"model_version":"2"}'
```

## FastAPI, Docker и CI

После запуска сервиса откройте `http://127.0.0.1:8000/` в браузере. На странице `GET /` доступна русскоязычная форма: введите параметры клиента и нажмите «Рассчитать риск оттока».

После выпуска запустите API. В другом терминале проверьте готовность, версию и прогноз на синтетическом примере:

```bash
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/version
curl -s http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{"tenure":12,"MonthlyCharges":55.0,"TotalCharges":600.0,"Contract":"Month-to-month","InternetService":"DSL","PaymentMethod":"Mailed check","TechSupport":"No","OnlineSecurity":"No"}'
```

Ответ содержит класс, вероятность, порог, версию модели и `request_id`. Swagger UI доступен по `http://127.0.0.1:8000/docs`. Остановите Uvicorn через Ctrl+C перед запуском Docker или `.venv/bin/python -m pipeline.smoke_api`. Последняя команда сама запускает сервис и сохраняет [ответы](artifacts/api_smoke.json) и [логи](artifacts/api_smoke_logs.json).

Контейнер читает экспортированный пакет через `MODEL_PACKAGE_PATH=/model`. Дождитесь ответа `ready` от `/health` перед smoke-test. Проверка сравнивает контейнерный прогноз с локальным Registry и находит результат по ID в логе.

```bash
docker build -t mlops-churn-api:local .
docker run --rm -d --name mlops-churn-api-smoke -p 127.0.0.1:8000:8000 -v "$PWD/.deploy/portable:/model:ro" mlops-churn-api:local
curl -s http://127.0.0.1:8000/health
.venv/bin/python -m pipeline.smoke_docker
docker logs mlops-churn-api-smoke
docker stop mlops-churn-api-smoke
```

Пакет подключается только для чтения. При несовпадении run ID, порога или контрольных сумм проверьте, какой том смонтирован как `/model`. SHA-256 обнаруживает повреждение файлов; источник пакета должен быть доверенным. [Dockerfile](Dockerfile) · [Результат контейнерной проверки](artifacts/docker_smoke.json)

GitHub Actions на push, pull request или при ручном запуске восстанавливает данные и модели, проверяет gate, экспортирует модель, запускает pytest и собирает образ. На GitHub в проверке коммита `68dbd98` прошли 44 теста. Quality gate заблокировал baseline и допустил кандидата, Docker-образ успешно собран. [Протокол CI](https://github.com/GeorgijNevinny/mlops_proj/actions/runs/47661456749) · [Workflow](.github/workflows/ci.yml)

## Ручной откат и мониторинг

Для воспроизведения перехода **2 → 3 → 2** сначала выпустите версию 2. Затем выполните `.venv/bin/python -m pipeline.register_threshold_model`: это сохранённый baseline с ранее исследованным порогом 0,35. Уточните присвоенный номер в реестре. Повторите четыре команды выпуска с этим номером и новым run ID, затем выполните `.venv/bin/python -m pipeline.export_model --output .deploy/version3`. Запустите контейнер из примера выше с томом `.deploy/version3`, дождитесь готовности и проверьте `.venv/bin/python -m pipeline.smoke_docker --version 3 --output artifacts/smoke-check.json`. Остановите контейнер.

```bash
.venv/bin/python -m pipeline.rollback --version 2 --reason 'Учебная симуляция ухудшения качества'
.venv/bin/python -m pipeline.export_model --output .deploy/restored2
```

Перезапустите контейнер с томом `.deploy/restored2`, повторите smoke-test с `--version 2` и отдельным выходным файлом, затем остановите его. Откат сверяет прошлый выпуск, валидацию и Registry. Причина и время записываются локально; указывайте причину без сведений о клиентах. [Доказательства выпуска и отката](artifacts/rollback_report.json)

Для мониторинга версии 2 используйте восстановленный пакет и свободный порт 8000:

```bash
docker run --rm -d --name churn-monitoring-demo -p 127.0.0.1:8000:8000 -v "$PWD/.deploy/restored2:/model:ro" mlops-churn-api:local
.venv/bin/python -m pipeline.monitoring_demo
docker stop churn-monitoring-demo
.venv/bin/python -m pipeline.monitoring artifacts/monitoring_logs.json
.venv/bin/python -m pipeline.measure_container_inference
.venv/bin/python -m pipeline.quality_demo
```

В контрольной серии — 40 успешных прогнозов из 50 запросов, 10 намеренных 4xx и 0 серверных ошибок. Среднее время успешного HTTP-запроса — 9,5575 мс, p95 — 15,158499999999986 мс. Прямой вызов модели измерялся отдельно; значения, ресурсы и пороги реагирования собраны в разделе 7 [паспорта](project_passport.md).

## Если проверка не проходит

- **503 при старте.** Проверьте манифест и соответствие модели run ID в Registry. После смены манифеста перезапустите API, после смены пакета — контейнер. Настройки задаются в shell; файл `.env.example` служит образцом. Для экспорта из Registry оставьте `MODEL_PACKAGE_PATH` пустым. [Переменные окружения](.env.example)
- **422 или 413.** API отклоняет неизвестные поля и категории, отрицательные и неконечные числа до вызова модели. `TotalCharges` можно опустить или передать как `null`; пустая строка даёт 422. Ограничение тела по умолчанию — 16 384 байта.
- **Экспорт остановлен или порт занят.** Идентичный пакет используется повторно. Для другого манифеста сохраните прежний пакет и выберите свободный путь через `--output`. Порт 8000 одновременно использует один сервис.
- **Не найдены модель, eval или вход теста.** Выполните блок воспроизведения по порядку из корня проекта. При несовпадении SHA-256 проверьте источник CSV. Исходные клиентские записи и полные eval-входы восстанавливаются только локально.
