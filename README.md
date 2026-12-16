# OT Assistant — инфраструктура

Backend AI-помощника по охране труда (Республика Беларусь). Работает с **локальной**
моделью (Ollama) и с **внешним** OpenAI-совместимым API через единый слой
провайдеров. По умолчанию данные не покидают контур компании.

Полный план и архитектура — [PLAN.md](./PLAN.md).

## Что уже готово

- FastAPI-приложение с точкой входа `app.asgi:app`.
- Слой `LLMProvider`: `OllamaProvider`, `OpenAICompatProvider` (OpenAI, OpenRouter,
  корпоративный шлюз, vLLM, LM Studio), фабрика `build_providers`.
- `LLMRouter`: политики `local_only` / `hybrid` / `external_preferred`,
  маршрутизация по задачам (`chat`, `doc_generation`, `test_generation`),
  автоматический откат, health-check с кэшированием, guard-правила
  (`block_cloud_for`) для чувствительных запросов.
- **RAG**: загрузка PDF/DOCX/RTF, чанкинг по пунктам, локальные эмбеддинги (ONNX),
  Qdrant для векторного поиска + SQLite FTS5 для BM25, ответы со ссылками на пункты и защита
  от выдуманных ссылок.
- Конфигурация из YAML с подстановкой переменных окружения.
- Секреты — через `OT_SECRET_<REF>` или `keyring`, в конфиг не попадают.
- Журнал вызовов LLM в SQLite (провайдер, модель, токены, задержка, ошибка).
- Тесты: 56 штук — политики, откат, guard-правила, чанкинг, поиск, цитаты, HTTP API.

## Быстрый старт

```powershell
# 1. Установка зависимостей + проверка окружения
.\scripts\setup.ps1

# 2. Ollama: https://ollama.com/download/windows (если ещё не установлена)
ollama pull qwen2.5:3b-instruct

# 3. Запустить Qdrant (нужен установленный и запущенный Docker Desktop)
docker compose up -d qdrant

# 4. Запуск backend
.\scripts\run.ps1

# 5. Открыть клиент в браузере
start http://127.0.0.1:8756/
```

## Десктопная версия

Перед запуском десктопной версии запустите Qdrant:

```powershell
docker compose up -d qdrant
```

Затем на Windows приложение можно запустить в нативном окне:

```powershell
.\scripts\run-desktop.ps1
```

Скрипт запускает Ollama и backend автоматически. При закрытии окна сервера и Ollama,
запущенные приложением, останавливаются. Для управления моделью Ollama всё равно необходимо
установить Ollama и загрузить модель:

```powershell
ollama pull qwen2.5:3b-instruct
```

Проверка:

```powershell
curl http://127.0.0.1:8756/health
curl -X POST http://127.0.0.1:8756/api/chat -H "Content-Type: application/json" `
     -d '{\"question\": \"Нужен ли повторный инструктаж через 6 месяцев?\"}'
```

Если Ollama не установлена, `/health` вернёт `degraded`, а `/api/chat` — `503`
(это ожидаемое поведение: инфраструктура не зависит от наличия модели).

## Структура

```
config/
  llm.yaml            # провайдеры, политика, маршрутизация, guards
  app.yaml            # сервер, хранилище
backend/
  app/
    main.py           # create_app(config, providers, audit)
    asgi.py           # app = create_app() для uvicorn
    api/routes.py     # health, chat, config, probe
    core/config.py    # YAML + ${ENV} + валидация
    core/secrets.py   # OT_SECRET_<REF> / keyring
    services/llm/     # base, ollama, openai_compat, router, фабрика
    db/audit.py       # журнал вызовов LLM (SQLite)
  tests/              # pytest
  data/               # SQLite и индексы (не коммитится)
  docs/               # нормативные документы (не коммитится)
scripts/
  setup.ps1           # venv + зависимости + модель
  run.ps1             # запуск uvicorn
  check_env.py        # Python/CPU/RAM/диск/Ollama без сторонних пакетов
```

## Веб-клиент

Открывается по адресу **http://127.0.0.1:8756/** после `scripts/run.ps1`.
Одна HTML-страница без сборки и без интернета (никаких CDN), отдаётся самим backend.

Что умеет:

- **Статус** в шапке: сервис, политика, каждый провайдер (`готов` / `недоступен` / `отключён`).
- **Вопрос по документам**: ответ + список источников с номером пункта и величиной совпадения;
  предупреждения (`ответ без подтверждённых ссылок`, `модель назвала несуществующий пункт`)
  показываются бейджами.
- **Документы**: список загруженных, кнопка «Загрузить всё из backend/docs»,
  загрузка файла через выбор файла, удаление документа.

Файл: `backend/app/static/index.html` (монтируется в `main.py` на `/`, после всех API-роутов).

Desktop-оболочка (Electron) на этапе 5 просто откроет эту же страницу — интерфейс
не придётся переписывать.

## RAG: документы и ответы со ссылками

### Один раз: модель эмбеддингов

```powershell
.\.venv\Scripts\python.exe scripts\fetch_embedding_model.py
```

Скачивает `multilingual-e5-small` (ONNX, ~130 МБ) в `backend/data/models/`.
Дальше всё работает офлайн: модель считает векторы в процессе backend (~250 МБ RAM).
Qdrant хранит векторы локально в Docker volume `qdrant_data`; SQLite хранит тексты,
метаданные документов и полнотекстовый индекс. При первом запуске приложения старые
векторы из SQLite автоматически переносятся в Qdrant.

### Загрузка документов

Положите PDF/DOCX/RTF в `backend/docs/` и выполните:

```powershell
curl.exe -X POST http://127.0.0.1:8756/api/documents/ingest `
  -H "Content-Type: application/json" -d "{}"
```

Либо по одному файлу:

```powershell
curl.exe -X POST http://127.0.0.1:8756/api/documents/upload -F "file=@C:\docs\zakon-356z.pdf"
```

Повторная загрузка того же файла пропускается (сравнение SHA-256); изменённый
файл перезаписывается (`"replace": true`).

### Вопрос по документам

```powershell
curl.exe -X POST http://127.0.0.1:8756/api/rag/ask `
  -H "Content-Type: application/json" `
  -d "{\"question\": \"Как часто проводится повторный инструктаж?\", \"k\": 5}"
```

Ответ:

```json
{
  "answer": "Повторный инструктаж проводится не реже одного раза в шесть месяцев (Инструкция № 175, п. 3).",
  "sources": [{"number": 1, "chunk_id": 12, "document": "Инструкция № 175",
               "section": "3", "similarity": 0.92, "text": "..."}],
  "insufficient": false,
  "warnings": [],
  "provider": "local",
  "latency_ms": 9400
}
```

### Защита от выдумок

| Механизм | Что делает |
|---|---|
| Ответ только по фрагментам | системный промпт запрещает знания извне |
| `citations` + проверка диапазона | модель обязана указать номера фрагментов; несуществующие отбрасываются |
| Повтор при невалидном JSON | одна попытка переспросить, затем ответ помечается |
| Ссылки из метаданных | `[1]` → «(Документ, п. 3)»; **номер пункта модель не пишет** |
| `section_mismatch` | если модель всё же назвала пункт, которого нет в источниках — предупреждение |
| `insufficient: true` | нет подтверждённых ссылок → ответ считается неподтверждённым |
| `low_similarity` | лучшее совпадение ниже 0.70 — пометка о слабой опоре |

### Endpoints RAG

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/api/documents` | список загруженных документов |
| POST | `/api/documents/ingest` | загрузить файл или каталог (`path`, `directory`) |
| POST | `/api/documents/upload` | загрузка файла multipart-формой |
| DELETE | `/api/documents/{id}` | удалить документ и его фрагменты |
| POST | `/api/rag/ask` | ответ по документам со ссылками |
| GET | `/api/rag/search?q=&k=` | только поиск (для отладки) |

### Ограничения текущей версии

- Для работы поиска должен быть запущен Qdrant: `docker compose up -d qdrant`.
  Адрес и имя коллекции задаются через `OT_QDRANT_URL` и `OT_QDRANT_COLLECTION`.
- Сканы без текстового слоя не поддерживаются — нужен OCR.
- Переранжирование (reranker) пока не подключено.

## Конфигурация LLM

`config/llm.yaml`:

```yaml
llm:
  policy: hybrid          # local_only | hybrid | external_preferred
  providers:
    local:  { type: ollama,        base_url: http://127.0.0.1:11434, model: qwen2.5:3b-instruct }
    cloud:  { type: openai_compat, base_url: https://api.openai.com/v1, model: gpt-4o-mini,
              api_key_ref: cloud_openai }
  routing:
    chat:           [local, cloud]   # локальная основная, внешняя резерв
    doc_generation: [cloud, local]   # качество важнее скорости
  guards:
    block_cloud_for: [pii, incidents, internal_docs]
```

Политики:

| Режим | Поведение |
|-------|-----------|
| `local_only` | внешние провайдеры отключены полностью |
| `hybrid` | локальная основная, внешняя — резерв или по выбору |
| `external_preferred` | внешняя основная, локальная — резерв |

Переопределение без правки файла: `OT_LLM_POLICY=local_only`, `OT_CLOUD_BASE_URL`,
`OT_CLOUD_MODEL`, `OT_LOCAL_MODEL` (см. [.env.example](./.env.example)).
Файл `.env` в корне проекта загружается автоматически.

**Ключ внешнего API** задаётся как `OT_SECRET_CLOUD_OPENAI` (имя = `OT_SECRET_` +
`api_key_ref` в верхнем регистре) либо сохраняется в keyring:

```python
import keyring; keyring.set_password("ot-assistant", "cloud_openai", "sk-...")
```

## HTTP API

| Метод | Путь | Назначение |
|-------|------|-----------|
| GET | `/health` | статус сервиса и каждого провайдера |
| POST | `/api/chat` | запрос к LLM: `question` или `messages`, `task`, `category` |
| GET | `/api/config` | безопасный снимок конфигурации (без секретов) |
| POST | `/api/providers/{name}/probe` | принудительная проверка провайдера |

`category` учитывается guard-правилами: например, `category: pii` принудительно
оставляет только локальные провайдеры.

## Тесты и линт

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check backend
```

## Безопасность

- Секреты не хранятся в `config/*.yaml` и не попадают в `/api/config`.
- Внешние вызовы блокируются для категорий из `guards.block_cloud_for`.
- Для OpenAI автоматически отправляется `store: false` (отказ от хранения).
- Все обращения к моделям пишутся в `backend/data/app.db` (таблица `llm_calls`).
- Приложение не требует интернета: модель и БД локальны.

## Требования к развёртыванию (целевые)

Полностью локальный режим (`local_only`, модель 3B):

| | Минимум | Комфортно |
|---|---|---|
| ОС | Windows 10 22H2 / 11 | — |
| RAM | 8 ГБ | 16 ГБ |
| CPU | 4 ядра, AVX2 | 8 потоков |
| Диск | 10 ГБ (SSD) | 30 ГБ |
| GPU | не требуется | не требуется |

Раскладка RAM: Windows ~3 ГБ + Electron ~0.5 + backend ~0.5 + Ollama с 3B ~3.2 +
индекс ~0.2. Диск: Ollama 4 ГБ + модель 2 ГБ + зависимости и документы ~3 ГБ.

Только внешний API (без Ollama): 4 ГБ RAM, 2–3 ГБ диска, но категории `pii`,
`incidents`, `internal_docs` становятся недоступны (guard-правила) и данные
уходят третьей стороне. Подробности и профили развёртывания — в
[PLAN.md §11](./PLAN.md).

## Дальше по плану

1. Ingestion нормативных документов (PDF/DOCX/RTF → чанки → эмбеддинги → Qdrant + FTS5).
2. RAG-конвейер с цитатами и программной валидацией ссылок.
3. Генерация документов (DOCX), проверка знаний, календарь сроков инструктажей.
4. Desktop-оболочка Electron и установщик.
