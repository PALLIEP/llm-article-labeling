# SciAudit — разметка научных утверждений

Исследовательский проект по проверке научных утверждений и поиску доказательств в полных текстах статей с помощью LLM-агента.

## Что входит в репозиторий

- `src/` — загрузка статей, ранжирование блоков BM25, однопроходная LLM и агент с отдельной перепроверкой.
- `data/papers/` — локальные статьи с идентификаторами блоков. Версия ChaosBench воспроизводится из PDF NeurIPS 2024.
- `data/submission/` — входные утверждения, сведения об источниках, ответы моделей, ручная проверка и итоговая разметка.
- `data/robustness/` — варианты утверждений и форматирования статьи, манифест проверки эквивалентности и ответы агента.
- `scripts/` — подготовка корпуса, валидация, проверка комплектности и расчёт метрик.
- `reports/` — исследовательский отчёт и описание вклада.

## Установка и запуск

Команды выполняются из корня репозитория в PowerShell. Нужен Python 3.10+ и [Ollama](https://ollama.com/download).

```powershell
python -m pip install -r requirements.txt
ollama pull stablelm-zephyr:3b
python scripts/prepare_chaosbench.py
python scripts/prepare_robustness.py
python scripts/validate.py --kind input --path data/submission/inputs.jsonl
```

Если Ollama ещё не запущена, выполните `ollama serve` в отдельном терминале. По умолчанию используется HTTP API на `127.0.0.1:11434`. Для обоих методов выбрана StableLM Zephyr 3B, представленная Stability AI 7 декабря 2023 года, до первой публикации ChaosBench. У Ollama-варианта окно 4096 токенов. [Релиз StableLM Zephyr](https://stability-ai.squarespace.com/news-updates/stablelm-zephyr-3b-stability-llm) · [Тег Ollama](https://ollama.com/library/stablelm-zephyr:3b) · [История версий ChaosBench](https://arxiv.org/abs/2402.00712)

```powershell
python run.py --method baseline --input data/submission/inputs.jsonl --output data/submission/llm_raw.jsonl
python run.py --method agent --input data/submission/inputs.jsonl --output data/submission/agent_raw.jsonl
python run.py --method agent --input data/robustness/inputs.jsonl --output data/robustness/predictions.jsonl
```

`OLLAMA_MODEL`, `OLLAMA_HOST`, `OLLAMA_CONTEXT`, `OLLAMA_SEED` и `OLLAMA_TIMEOUT` можно задать переменными окружения. Эксперимент использует `stablelm-zephyr:3b`, контекст 4096, температуру 0, seed 42, repeat penalty 1.12, лимит 256 выходных токенов, `--max-context-chars 4200` и `--top-k 8`. При замене модели для сценария без доступа к публикации при предобучении нужна та же проверка даты выпуска весов.

Baseline отправляет весь текст, если он помещается, иначе выбирает цельные блоки BM25 и подаёт их в порядке статьи за один вызов. Агент ранжирует блоки всего корпуса, отправляет до восьми кандидатов на проверку и выполняет отдельный вызов для перепроверки. Для него переиспользуются процитированные блоки и до трёх новых кандидатов. У обоих методов один лимит на объём источника в запросе. В `logs/` сохраняются ID переданных блоков, параметры, число токенов, исходный ответ Ollama, а у агента также ранжирование, предварительный и итоговый вердикты. При записи в JSONL повторяющиеся ID и теги сворачиваются в уникальные списки. Оригинальный текст ответа сохраняется в журнале.

Для воспроизведения абляции на тех же входах запустите агент с `--no-self-check` и сохраните ответы в отдельный файл в `outputs/`.

### Локальный запуск из чистой копии

Скрипты работают из любой папки после клонирования: нужен Python 3.10+ и Ollama, установленная штатно. Из корня репозитория:

```powershell
python -m pip install -r requirements.txt
ollama pull stablelm-zephyr:3b
ollama serve        # отдельный терминал, если служба не запущена
```

Затем в соседнем терминале:

```powershell
python run.py --method baseline --input data/submission/inputs.jsonl --output outputs/llm_raw.jsonl
python run.py --method agent    --input data/submission/inputs.jsonl --output outputs/agent_raw.jsonl
```

`OLLAMA_MODEL`, `OLLAMA_HOST`, `OLLAMA_CONTEXT`, `OLLAMA_SEED` и `OLLAMA_TIMEOUT` читаются из переменных окружения; по умолчанию используются `stablelm-zephyr:3b`, `http://127.0.0.1:11434`, контекст 4096, seed 42 и таймаут 300 секунд. Корпуса статей восстанавливаются командами `python scripts/prepare_chaosbench.py` и `python scripts/prepare_syntsbench.py` (PDF не хранятся в репозитории, каждая команда проверяет SHA‑256).

Если на машине с видеокартой NVIDIA загрузка модели падает с `llama runner process has terminated: exit status 2`, запустите сервер с принудительным CPU:

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
ollama serve
```

## Человеческая проверка

Записи можно создавать в соответствующих файлах JSONL или добавлять отдельными строками командой `python scripts/check_submission.py --enter manual`. Допустимы также `--enter llm_corrected`, `--enter agent_corrected`, `--enter reviews` и `--enter final_annotations`. Поля показаны в `data/examples/` и описаны в `schemas/`. Для `llm_corrected` и `agent_corrected` укажите в `human_minutes` время сверки и исправления ответа человеком, в минутах. Если время внесено по оценке, отметьте это в отчёте. В ручной разметке ChaosBench значение `0` заполняет обязательное поле схемы. Если сверяетесь с PDF, в корпусе ищите нужный блок по `page`, `section` и `label`.

Оба исходных файла с ответами моделей сохраняются отдельно. В исправлениях документируйте, какие метки или ссылки изменились. Каждую финальную запись подтверждает второй участник. Для перефразирований и форматирования отмечайте проверку эквивалентности после сверки, например:

```powershell
python scripts/prepare_robustness.py --confirm chaosbench_01_claim_paraphrase --reviewer student_02
```

## Измерения

```powershell
python -m unittest discover -s tests -v
python scripts/validate.py --kind prediction --path data/submission/agent_raw.jsonl --inputs data/submission/inputs.jsonl
python scripts/check_submission.py --data-dir data/submission
python scripts/score.py --gold data/submission/final_annotations.jsonl --pred data/submission/llm_raw.jsonl --corrected data/submission/llm_corrected.jsonl
python scripts/score.py --gold data/submission/final_annotations.jsonl --pred data/submission/agent_raw.jsonl --corrected data/submission/agent_corrected.jsonl
python scripts/score.py --gold data/submission/final_annotations.jsonl --pred data/submission/agent_raw.jsonl --manifest data/robustness/manifest.jsonl --variant-input data/robustness/inputs.jsonl --variants data/robustness/predictions.jsonl
```

Код возвращает точность вердиктов, матрицу ошибок, macro-F1, precision и recall по блокам, совпадение наборов доказательств, изменения при человеческой проверке и время. В строках с несовпадением приводит ID, пропущенные и лишние блоки, а также обоснования для разбора. Для командной проверки устойчивости объедините как минимум восемь проверенных утверждений, каждое с двумя вариантами. В части ChaosBench подготовлены шесть.

## Корпус ChaosBench

`scripts/prepare_chaosbench.py` закрепляет официальный PDF по SHA‑256. Извлекаются все 15 страниц основной публикации, включая библиографию, обе таблицы с именованными столбцами, подписи, формулы и текстовые описания всех восьми рисунков. У графиков сохраняются подписи, оси, серии и читаемые тенденции. Точные значения линий можно сверить по PDF. Отдельный файл Supplementary Material доступен у издателя. Корпус закреплён за 15-страничной основной версией.

PDF, локальный JSON полного текста и его форматированный вариант исключены из Git. Их можно воспроизвести без внешнего API модели. [Публикация NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/4d3684dd7926754b48bc6cd99a840232-Abstract-Datasets_and_Benchmarks_Track.html)

## Другие статьи команды

В архиве команды также подготовлены шесть утверждений и полный текст SynTSBench, 2025. Скрипт подготовки корпуса — `scripts/prepare_syntsbench.py`. Ручная разметка, ответы baseline и агента и их проверенные версии лежат в `data/submission/`, отдельного черновика больше нет.

Часть ReTRE, 2026 содержит шесть утверждений, полный текст статьи, ручную разметку и исходные ответы baseline и агента. Исправленные ответы сохранены со статусом `draft`, их автору предстоит проверить. Для проверки устойчивости подготовлены два утверждения с двумя вариантами. Манифест отражает состояние проверки эквивалентности из исходного архива.

Оригиналы статей и состав экспериментальных данных отражены в `data/submission/paper_sources.jsonl`. Разметка и результаты всех статей объединены по `instance_id`. Для вычисления общих метрик нужны независимые проверки и согласованные итоговые записи.

## Корпус SynTSBench


`scripts/prepare_syntsbench.py` воспроизводит корпус второй статьи команды — SynTSBench (NeurIPS 2025, Datasets and Benchmarks Track, 45 страниц). PDF закреплён по SHA‑256, вывод — `data/papers/SYNTSBENCH_2025.json`.

Что попадает в корпус:

- страницы 1–13 (основной текст, благодарности, библиография) и 21–45 (приложения A–D). Чек-лист NeurIPS на страницах 14–20 — это анкета издателя, а не научный текст статьи, поэтому он исключён; исключение зафиксировано здесь;
- 18 таблиц. Плотные числовые таблицы (2–6, 8–13, 17, 18) собираются построчно: строки берутся по координатам, столбцы — по заголовку, подпись строки привязывается по вертикали, потому что в PDF она выровнена по центру группы строк. Таблицы с текст-в-ячейках (1, 14, 15, 16) и таблица отметок (7) сохраняются в визуальной раскладке, чтобы не приписывать числа не тем столбцам;
- подписи всех 36 рисунков. Сами графики не оцифрованы: для каждого рисунка добавлен блок `other` с явным указанием ограничения, значения читаются по PDF. Содержимое рисунков не додумывается;
- подстрочные и надстрочные индексы (MSE_Obs, MSE_True, x_t) возвращаются в текст строки: без этого «MSE_Obs» превращалось в «MSE», а это разные метрики.

Ограничение корпуса: текст страницы собирается из текстового слоя PDF, поэтому формулы остаются частично нечитаемыми (символы `(cid:NN)`), а переносы LaTeX сохраняются как «fore- casting». Для проверки чисел в спорных случаях используйте PDF.

`data/papers/SYNTSBENCH_2025.pdf` не коммитится (условия распространения), JSON-корпус коммитится: он воспроизводится скриптом из PDF с закреплённой контрольной суммой.
