# ComfyUI в Docker: сборка, запуск, переустановка

Документ описывает, как устроена сборка `/media/confyui`, какие образы иcompose-файлы
существуют, что означает каждый флаг запуска и — главное — **что нужно проверить и
пересоздать после переустановки**, чтобы не потерять локальные исправления.

Дата последней проверки: 2026-10-05.

---

## 1. Раскладка по каталогам

- `/media/confyui/Docker/` — Dockerfile, compose-файлы, этот документ.
- `/media/confyui/src/ComfyUI/` — код ComfyUI. Монтируется в контейнер как `/app`.
  Обновляется на хосте через `git pull`, образ пересобирать не нужно.
- `/media/confyui/custom_nodes/` — ноды. Монтируется как `/app/custom_nodes`.
  Отдельный том, иначе монтирование `/app` из `src/` затерло бы ноды из образа.
- `/media/confyui/models/` — модели, 319 GB. Монтируется как `/app/models`.
  В образ **не попадают**, приходят только через том.
- `/media/confyui/wheels/` — wheels для сборки (torch, cuda-библиотеки, xformers,
  nunchaku, facexlib, sageattention). Собирать без интернета можно.
- `/media/confyui/output/`, `input/`, `user/`, `logs/` — данные, через тома.
- `/media/ssd120/comfyui-temp` → `/app/temp-ssd`. Временные файлы на SSD.
- `/media/confyui/Docker/Dockerfile.dockerignore` — **действующий** для основной сборки.
  Docker отдаёт приоритет файлу `<имя-Dockerfile>.dockerignore`, лежащему рядом с
  Dockerfile, поэтому корневой `/media/confyui/.dockerignore` при сборке основного
  образа не применяется. Исключает `models/`, `output/`, `input/`, `user/`, `logs/`,
  `temp/`, `.git/`, `*.log`, `*.tar.gz`, кэши питона. Без него контекст сборки
  раздувается на 319 GB и уходит в dockerd целиком.
  Два файла различаются и содержат разные списки исключений — править нужно тот,
  что рядом с Dockerfile.
  `custom_nodes/` исключать нельзя: это часть исходников, Dockerfile туда клонирует ноды.
  `wheels/` исключать нельзя: оттуда берутся torch, nunchaku, xformers, sageattention.

---

## 2. Образы

Образ **один**:

- `comfyui:local` = `cf2756f3a089` — production, 42 GB, Python 3.11.17.

Удалены 2026-10-05 вместе с очисткой диска (освобождено ~43 GB):

- `comfyui:local-py31117` — алиас на тот же `cf2756f3a089`, удалён как лишний тег.
- `comfyui:local-sage-2.2.0` = `3bbabbdf6f0d` — sageattention 2.2.0 поверх production,
  уникальных данных всего 38 MB. Причина удаления: видеокарта **RTX 3090 (sm_86,
  Ampere)**, а выигрыш SageAttention 2.x приходит на Blackwell (FP8/FP4) и на Ampere
  не реализуется. Плюс sage не был проверен ни одной полной генерацией.
- `comfyui:local-py3110rc1-baseline` = `4d2a0fb3b911`, 24.9 GB — откат на Python 3.11.0.
- `comfyui:facexlib-overlay` = `edf745300516`, 18.05 GB — старый torch 2.7, не используется.

Реконструкция удалённых образов описана в `Dockerfile.sage` и `Dockerfile.overlay`;
сами Dockerfile остались, образы нужно пересобрать.

Проверить:

```
docker images | grep comfy
```

Должна быть одна строка `comfyui:local`.

---

## 3. Что внутри образа

- База: `nvidia/cuda:12.6.3-devel-ubuntu22.04`.
- Python 3.11.
- `torch==2.9.0+cu130`, `torchvision==0.24.0+cu130`, `torchaudio==2.9.0+cu130`,
  `triton==3.5.0`.
- `xformers==0.0.33` — единственная версия, собранная под torch 2.9: у неё в METADATA
  ровно `torch==2.9.0`. 0.0.34 и 0.0.35 идут на 2.10, 0.0.31 на 2.7.1.
- `nunchaku-1.2.1+cu13.0torch2.9`.
- `facexlib==0.3.0` + `filterpy==1.4.5` — **важно**: одноимённый пакет на PyPI
  (`facexlib-0.1.1`) пустышка, 3 KB, ноль `.py` файлов, `import facexlib` падает.
  Настоящий 0.3.0 ставится из git-репозитория xinntao/facexlib, wheel собран заранее.
  `filterpy` обязателен: `facexlib/__init__.py` тянет `.tracking -> kalman_tracker.py
  -> filterpy.kalman`. На PyPI filterpy только sdist, поэтому `--only-binary`.
  Оба ставятся `--no-deps` и **после** requirements нод, иначе requirements
  ComfyUI-nunchaku снова притащит пустышку 0.1.1.
- `comfy_kitchen==0.2.37`.
- `sageattention` **не установлен**. Раньше ставился `--no-deps` только в отдельный
  sage-образ (`Dockerfile.sage`), потому что пакет не декларирует Requires-Dist, а его
  `setup.py` подтянул бы pinned torch/triton из контекста сборки и сломал работающий
  CUDA 13.0 стек. Образ удалён 2026-10-05 — sage не даёт преимущества на RTX 3090.
- `flash-attn` **отсутствует осознанно**: официальных сборок под cp311 нет, флаг
  `--use-flash-attention` приводит к падению старта. Внимание обслуживает встроенный
  SDPA-флеш torch.

### Флаги, которых не должно быть в production

- `--use-flash-attention` — нет flash_attn, старт падает.
- `--enable-triton-backend` — убран 2026-10-05. На triton 3.5.0 JIT-компилятор падает
  с `Segmentation fault` в своём AST-обходе при компиляции
  `apply_rope_split_half`:
  `comfy_kitchen/backends/triton/rope.py:205 -> triton/jit.py:419 -> compile ->
  make_ir -> ast_to_ttir -> visit_Module -> code_generator.py:1606 -> Fatal Python error`.
  Падает текстовый энкодер Qwen3-VL 32B на первом RoPE, то есть **до сэмплирования**:
  `nodes_minimax_h3.py:157 -> qwen3vl.py:66 -> qwen35.py:514 -> llama.py:612 apply_rope`.
  SIGSEGV не ловится и перезапускает весь ComfyUI. Без флага comfy_kitchen выбирает
  backend `cuda`, у которого возможностей больше, чем у triton.
  Проверка: в логах должна быть строка `Found comfy_kitchen backend cuda`,
  строка про triton — отсутствовать.

### Сборка

```
cd /media/confyui
docker compose -f Docker/docker-compose.yml build comfyui
```

Если sage-слой понадобится заново (рецепт сохранён, но на RTX 3090 он не даёт
прироста — см. раздел 2), контекст сборки — корень `/media/confyui`:

```
docker build -f Docker/Dockerfile.sage -t comfyui:local-sage-2.2.0 .
```

Переименовывать wheel нельзя: pip разбирает имя по PEP 427 и отвергает файл
с другим числом частей (`Invalid wheel filename`).

---

## 4. Варианты запуска

Все команды — из `/media/confyui/Docker`. `--no-build` обязателен: в основном compose
есть `build:`, и compose попытался бы пересобрать 42 GB образ. `--pull never`
дополнительно запрещает попытку скачать образ. Существующий `comfyui:local`
не пересобирается и не скачивается.

С 2026-12-04 физическая карта обязательна и задаётся только через
`COMFYUI_GPU_UUID` — полный NVIDIA GPU UUID, а не хостовый индекс 0/1. Без неё
compose падает до создания контейнера. Значение берётся из `.env` (см.
`.env.example`) или из окружения вызывающей стороны. Предпочтительный путь —
`scripts/compose-up.sh`: он сначала проверяет формат и наличие UUID на хосте,
затем вызывает compose. Подробности — в разделе 9.

Вариантов два, оба на одном образе `comfyui:local`:

- **Production (Z-Image Turbo, `--highvram`)** — это текущий дефолт:

```
COMFYUI_GPU_UUID=GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx \
  scripts/compose-up.sh -- --force-recreate
```

- **MiniMax-H3 (без `--highvram`)**:

```
COMFYUI_GPU_UUID=GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx \
  scripts/compose-up.sh -f docker-compose.minimax.yml -- --force-recreate
```

Возврат к production:

```
COMFYUI_GPU_UUID=GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx \
  scripts/compose-up.sh -- --force-recreate
```

Прямой вызов без скрипта тоже возможен, но тогда формат и существование UUID
не проверяются — только непустота:

```
COMFYUI_GPU_UUID=GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx \
  docker compose -f docker-compose.yml up -d --force-recreate --no-build --pull never comfyui
```

### Главная грабли: compose заменяет `command` целиком

Нельзя складывать два override, которые задают `command`: compose не дописывает флаги,
а подставляет свою строку целиком. На этом раньше молча пропадал `--use-sage-attention`
из `docker-compose.sage.yml`: поднимался образ с sageattention, но backend оставался
xFormers, и A/B сравнивал одно и то же под разными именами. Ни `compose config`,
ни `up` эту ошибку не показывают.

**Правило: у любого override, который задаёт `command`, полная строка запуска должна
быть написана целиком.** Поэтому `docker-compose.minimax.yml` содержит весь `command`,
а не только дельту.

### Проверка, что поднялся нужный вариант

```
docker compose -f docker-compose.yml config -q
docker logs comfyui 2>&1 | sed 's/\x1b\[[0-9;]*m//g' \
  | grep -E "Set vram state|Using xformers attention$|Total VRAM"
```

Ожидается ровно одна строка `Set vram state` и одна строка про attention:

- `HIGH_VRAM` + `Using xformers attention` — production baseline.
- `NORMAL_VRAM` + `Using xformers attention` — MiniMax, так и должно быть.

Строки про sage больше не встречаются: пакет не установлен, флаг не используется.

---

## 5. Память: почему ComfyUI показывает 72 ГБ, а не 96

### Симптом

ComfyUI печатал `total RAM 95396 MB` (93.16 GiB) и панель мониторинга показывала
`56.39% (52.53 ГиБ из 93.16 ГиБ)`, хотя реальная память узла — 72 GiB.

### Диагноз

`/proc/meminfo` **внутри контейнеров** отдаёт `97685932 kB` = 93.16 GiB, тогда как
хост и `docker info` сходятся на `77309411328` байт = ровно 72 GiB (`75497472 kB`).
Расхождение системное, а не особенность ComfyUI:

- столько же отдают `rag-faiss-service-gpu1`, `infinity-gpu1`, `quart-core`;
- столько же отдаёт свежий `docker run --rm comfyui:local` из того же образа;
- у всех контейнеров `boot_id` `7de437fd…`, у хоста `3f865178…` — а `boot_id` не
  namespace'ится, такого расхождения быть не должно;
- при этом kernel `7.0.14-20-pve` и UUID GPU `fe61ade2-d2c2-6c45-824f-5fea31d2abfd`
  совпадают, то есть хост тот же.

cgroup-лимита у контейнера нет (`memory.max = max`), поэтому psutil ничем себя не
ограничивает и берёт неверное значение как есть.

**Первопричина не устранена** — платформенная расхождёнка `/proc/meminfo` остаётся.
Сделано переопределение, чтобы неверное число не показывалось.

### Что изменено (два файла)

1. `/media/confyui/src/ComfyUI/comfy/system_memory.py`
   - добавлена функция `_ram_override_bytes()`, читающая `COMFY_TOTAL_RAM_MB`;
   - `virtual_memory_total()` при установленной переменной возвращает её значение
     (с учётом cgroup-лимита, если он меньше), иначе поведение прежнее;
   - предупреждение печатается один раз, а не на каждый вызов;
   - **`virtual_memory_available()` не тронут** — логика вытеснения моделей
     осталась прежней.

2. `/media/confyui/custom_nodes/ComfyUI-Crystools/general/hardware.py`
   - `getStatus()` больше не берёт `psutil.virtual_memory()` напрямую, а использует
     `comfy.system_memory.virtual_memory_total()` / `virtual_memory_available()`
     и сам считает процент от исправленного total;
   - при неудачном импорте `comfy` остаётся откат на psutil.

3. `/media/confyui/Docker/docker-compose.yml`
   - `COMFY_TOTAL_RAM_MB=73728` (72 GiB в MiB). Все override наследуют переменную.

### Почему в Crystools пришлось править отдельно

Панель мониторинга с процентами RAM/VRAM/GPU — это **ComfyUI-Crystools**, а не фронтенд
ComfyUI. Фронтенд читает `ram_total`/`ram_free` из `/system_stats` и показывает верное
значение сразу. Crystools же отдаёт статус отдельным WebSocket-потоком через
`server/monitor.py` → `getStatus()` в `general/hardware.py`, где стоял прямой
вызов psutil. Поэтому правки ComfyUI оказалось недостаточно.

### Проверка

```
docker logs comfyui 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E "total RAM|COMFY_TOTAL_RAM_MB"
curl -s --noproxy '*' http://localhost:8188/system_stats \
  | python3 -c "import json,sys; print(json.load(sys.stdin)['system']['ram_total'])"
```

Оба должны давать 72 GiB (`73728 MB` / `77309411328` байт). Панель обновляется по
WebSocket, поэтому после правки нужна перезагрузка страницы браузера.

Значение выводится один раз в лог при старте; в UI меняется постоянно.

---

## 6. Что делать при переустановке / пересборке

### Переживает всё

Всё в bind-mount томах: код, ноды, модели, workflows, output, input, user, логи.
Пересборка образа их не трогает.

### Требует внимания

Оба исправленных файла лежат в **git-репозиториях**, поэтому их может затереть
`git pull` или обновление нод. Оба репозитория подтверждают, что правка на месте:

```
git -C /media/confyui/src/ComfyUI status --porcelain comfy/system_memory.py
# ожидается:  M comfy/system_memory.py

git -C /media/confyui/custom_nodes/ComfyUI-Crystools status --porcelain general/hardware.py
# ожидается:  M general/hardware.py
```

Если после обновления строки `M` нет — патч потерян. Проверка после `git pull`:

```
grep -n COMFY_TOTAL_RAM_MB /media/confyui/src/ComfyUI/comfy/system_memory.py
grep -n "comfy.system_memory" /media/confyui/custom_nodes/ComfyUI-Crystools/general/hardware.py
```

Пустой вывод означает, что правку нужно перенести заново (описание — в разделе 5).

Файлы не в образе, а в томах, так что пересборка образа их не потеряет — потеряет
только `git pull` внутри этих репозиториев.

### Чеклист после любого старта

1. `COMFYUI_GPU_UUID=... docker compose -f docker-compose.yml config -q` —
   конфиг валиден (без переменной команда обязана падать).
2. `docker ps` — контейнер `healthy`.
3. `docker logs comfyui | grep -E "Set vram state|attention|total RAM"` —
   ровно одна строка vram state, одна строка attention, `total RAM 73728 MB`.
4. `curl -s --noproxy '*' http://localhost:8188/system_stats` — HTTP 200,
   `ram_total` = 77309411328.
5. Панель Crystools в UI — ~72 ГиБ, а не 93.
6. `docker exec comfyui nvidia-smi --query-gpu=uuid,name,temperature.gpu --format=csv`
   — ровно одна карта, её UUID совпадает с `COMFYUI_GPU_UUID`, температура в норме.

### Откат

```
COMFYUI_GPU_UUID=GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx \
  scripts/compose-up.sh -- --force-recreate
```

Это возвращает production baseline: образ `comfyui:local`, `--highvram`,
xFormers, переменная `COMFY_TOTAL_RAM_MB` на месте.

До перехода на UUID основной compose использовал хостовый индекс `1`
(`NVIDIA_VISIBLE_DEVICES=1`, `device_ids: ['1']`). Чтобы восстановить ровно ту
же карту, перед первым запуском по новому контракту снимите UUID, который
соответствовал индексу 1, и сохраните его:

```
nvidia-smi --query-gpu=index,uuid,pci.bus_id --format=csv,noheader
```

Дальше передавайте этот UUID как `COMFYUI_GPU_UUID`. После перезагрузки или
обновления драйвера индекс мог измениться — UUID остаётся стабильным, поэтому
ориентироваться нужно только на него.

Откат на torch 2.7 больше не переключается готовым образом — `comfyui:local-py3110rc1-baseline`
удалён 2026-10-05. Если откат понадобится, сначала пересобрать
`docker build -f Docker/Dockerfile.overlay -t comfyui:torch27 .`, затем указать новый тег
в `image:` основного compose.

---

## 7. Известные грабли

- **pip внутри работающего контейнера исчезает** при `--force-recreate`: контейнер
  создаётся заново из образа. Всё, что ставилось руками, нужно закладывать в
  Dockerfile. Именно поэтому любой дополнительный пакет (например, sageattention)
  обязан жить в отдельном слое, а не быть поставленным в контейнер на лету.
- **`/app/temp` нельзя монтировать**: ComfyUI на старте делает `shutil.rmtree(temp_dir)`
  и получает `EBUSY` на mountpoint. Поэтому `/app/temp-ssd` — отдельный mountpoint,
  а `--temp-directory` указывает на подкаталог `/app/temp-ssd/work`.
- **Комментарии внутри `command:` попадают в саму строку** и ломают запуск
  (`invalid command line string`). Пояснения держим над блоком, не внутри.
- **В `logging` ComfyUI используется `msg % args`**, то есть плейсхолдер `%s`.
  Строка с `{}` и аргументами падает с
  `TypeError: not all arguments converted during string formatting`,
  и запись лога теряется целиком.
- **`facexlib` с PyPI — пустышка**, см. раздел 3.
- **`docker info` и `/proc/meminfo` внутри контейнера расходятся**, см. раздел 5.
- **Панель мониторинга — это Crystools**, а не фронтенд ComfyUI. Правки только
  в ComfyUI для неё недостаточно.
- Сторожевой контейнер `gpu-telemetry-power` (quart-platform) держит потолок 84 °C
  ради ресурса чипа. Лимит мощности карты — 350 W, сторожевой задаёт верхнюю границу,
  а не урезает ниже неё. В benchmarks не вмешиваться.

---

## 8. MiniMax-H3: состояние

- Модель `minimax_h3_fl2va_pruned_int8_convrot` ~20 GB при bf16, карта 24 GB.
  Суффикс `convrot` означает, что чекпоинт рассчитан на потоковый оффлоад,
  поэтому `--highvram` для MiniMax **непригоден**: чекпокт `int8_convrot` требует
  streaming offload, и sampler падает с OOM на
  `model_patcher.py:1282 partially_load -> detach -> unpatch_model -> model.to(offload_device)`.
  Наблюдаемый пик — 24098 из 24576 MiB.
- В MiniMax-режиме `NORMAL_VRAM`, `--highvram` убирается, остальные флаги как в production.
- Выбран t2v-workflow: i2v и r2v требуют отсутствующих `mecha_dragon_lightning.png`
  и `red_superboy_on_city_roof.png`.
- Активная ветка — сырая модель, 20 шагов, turbo-LoRA не подключён.
- Метрика A/B — **только чистое время сэмплирования** (`SamplerCustomAdvanced`).
  End-to-end зашумлён загрузкой 15 GB текстового энкодера и 20 GB модели с диска:
  холодный прогон 1135 s total против 93 s sampling.
- Тепловой протокол: каждый прогон стартует при температуре **не выше 45 °C**,
  иначе последующие прогоны серии идут на уже прогретой карте и результат смещён.
- **Сравнение xFormers против SageAttention признано неактуальным и закрыто 2026-10-05.**
  Видеокарта — RTX 3090 (sm_86, Ampere); преимущество SageAttention 2.x реализуется на
  Blackwell (FP8/FP4) и на Ampere не проявляется. Образ sage и оба его compose-override
  удалены. Оценка основана на архитектуре, а не на завершённом замере: финальный
  термоконтролируемый прогон MiniMax был прерван перезагрузкой сервера.

Вспомогательные скрипты лежат вне репозитория: `/media/ssd120/tmp/opencode/`
(`flatten_wf.py`, `bench_h3.py`, `gpu_telemetry.py`) — при переустановке узла
пересоздать заново.

---

## 9. Выбор физической GPU по UUID и контракт с infra-quart

Связанные задачи: `infra-quart #910` (транзакционный контроллер) и
`quart-core #376` (GPU Scheduler).

### 9.1. Назначение `COMFYUI_GPU_UUID`

- `COMFYUI_GPU_UUID` — полный NVIDIA GPU UUID вида
  `GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`.
- Одна и та же переменная подставляется в два места `docker-compose.yml`:
  `NVIDIA_VISIBLE_DEVICES` и
  `deploy.resources.reservations.devices[].device_ids`. Поэтому Docker GPU
  reservation и переменная контейнера не могут указать на разные карты.
- Значение обязательно. Если оно не задано или пусто, compose падает на
  интерполяции до создания контейнера.
- Формат и наличие карты на хосте проверяет `scripts/preflight-gpu.sh`
  (коды выхода: `2` — не задано/пусто/неверный формат, `3` — инвентаризация GPU недоступна, завершилась ошибкой или некорректна,
  `4` — синтаксически верный, но такой карты нет). Обёртка
  `scripts/compose-up.sh` вызывает preflight перед `docker compose up`.
- ComfyUI сам физическую карту не выбирает и не переключает.

### 9.2. Физический UUID и локальный CUDA-индекс — не одно и то же

- Физическая идентичность карты — только UUID (и PCI bus ID). Хостовый индекс
  `0`/`1` из `nvidia-smi` нестабилен: он может измениться после перезагрузки,
  обновления драйвера или изменения состава карт. На 2026-12-04 фактическое
  соответствие: `GPU-fe61ade2-d2c2-6c45-824f-5fea31d2abfd` — индекс 0,
  bus `0A:00.0`; `GPU-223a3111-4438-495f-b712-7ed2ca42da90` — индекс 1,
  bus `0C:00.0`. Опираться на эти индексы нельзя.
- `CUDA_VISIBLE_DEVICES=0` внутри контейнера — локальный индекс единственной
  проброшенной карты. Он всегда `0` и не является выбором физической карты.
  Значение `1` внутри однокарточного контейнера указывало бы на несуществующую
  вторую карту.
- До перехода на UUID production использовал именно хостовый индекс `1`
  (`NVIDIA_VISIBLE_DEVICES=1`, `device_ids: ['1']`). Это и был дефект: смысл
  индекса зависел от порядка перечисления, а не от железа.

### 9.3. Проверка конфигурации для обеих карт

Синтаксис и подстановка:

```
COMFYUI_GPU_UUID=GPU-fe61ade2-d2c2-6c45-824f-5fea31d2abfd \
  docker compose -f docker-compose.yml config -q

COMFYUI_GPU_UUID=GPU-223a3111-4438-495f-b712-7ed2ca42da90 \
  docker compose -f docker-compose.yml config -q
```

Проверка, что reservation и переменная контейнера совпадают:

```
COMFYUI_GPU_UUID=GPU-223a3111-4438-495f-b712-7ed2ca42da90 \
  docker compose -f docker-compose.yml config --format json \
  | python3 -c 'import json,sys; s=json.load(sys.stdin)["services"]["comfyui"]; \
print(s["environment"]["NVIDIA_VISIBLE_DEVICES"]); \
print(s["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"]); \
print("CUDA:", s["environment"]["CUDA_VISIBLE_DEVICES"])'
```

Ожидается: обе строки с UUID совпадают, `CUDA: 0`.

Автоматические регрессионные тесты:

```
pytest -q tests/test_gpu_selection.py
```

Тесты вызывают реальный `docker compose config` и `scripts/preflight-gpu.sh`,
берут UUID из живого `nvidia-smi`, проверяют обе карты, негативные сценарии
(нет значения, пусто, неверный формат, неизвестный UUID), сохранение runtime-
параметров и то, что конфигурации для двух карт отличаются **только** полем
идентичности GPU. Тесты обязательны: отсутствие инструмента или двух разных GPU UUID приводит к ошибке. CI использует `COMFYUI_TEST_SYNTHETIC_GPU=1` для синтетической инвентаризации, но запускает реальный `docker compose config`. На хосте этот флаг не задаётся. `python3 -m unittest discover -s tests -p test_launch_contract.py` проверяет точные параметры запуска через изолированные подставные исполняемые файлы, без запуска контейнера.

### 9.4. Безопасный запуск без пересборки образа

- `scripts/compose-up.sh` запускает
  `docker compose --env-file /dev/null -p confyui -f docker-compose.yml up -d --no-build --pull never --no-deps comfyui`.
- `--no-build` запрещает сборку, `--pull never` запрещает попытку скачивания.
  Существующий образ `comfyui:local` (~42.9 GB) не пересобирается и не
  обновляется.
- Сначала выполняется `scripts/preflight-gpu.sh`; при ошибке контейнер не
  запускается.
- Разрешённые опции строго ограничены: `-f docker-compose.minimax.yml` и/или
  `-- --force-recreate` (в указанном порядке). Остальные параметры отклоняются.
  Проект фиксирован как `confyui`, `COMPOSE_REMOVE_ORPHANS=false`, `--no-deps`.
  Контроллер обязан использовать проверенное окружение Docker на нужном хосте.

### 9.5. Ограничения самостоятельного запуска ComfyUI

- ComfyUI не арендует и не освобождает GPU, не управляет GPU Scheduler и не
  останавливает `RAG_ollama`, `infinity`, `quart-core` или другие сервисы.
- Физическое переключение карты выполняет только внешний транзакционный
  контроллер `infra-quart` после решения Scheduler и завершения активных задач.
- Порт `8188` в этой задаче не переносится на постоянно работающий управляющий
  шлюз — это отдельная интеграционная задача.
- Прямой `docker compose up` без preflight проверяет только непустоту
  переменной, но не формат и не существование UUID. Для production-пути
  использовать `scripts/compose-up.sh`.

### 9.6. Контракт с транзакционным контроллером infra-quart

Контроллер — единственный, кто решает, какая карта достаётся ComfyUI. Репозиторий
`comfyui-config` предоставляет только параметризованный запуск, не Scheduler и не
API аренды.

Входные данные контроллера:

- `COMFYUI_GPU_UUID` — обязательный, канонический `GPU-<uuid>`; контроллер
  обязан получать его из свежего `nvidia-smi --query-gpu=uuid` и никогда не
  передавать индекс `0`/`1`.
- опционально `-f docker-compose.minimax.yml` для режима MiniMax-H3.

Ожидаемая последовательность:

1. Scheduler `quart-core` закрывает допуск и подтверждает завершение учтённых задач.
   Само подтверждение drain не разрешает физическую остановку: контроллер отдельно
   проверяет всех участников, здоровье второй карты, владение и освобождение GPU.
2. Контроллер `infra-quart` устанавливает `COMFYUI_GPU_UUID` в окружении
   явно (без fallback на `.env`; обёртка игнорирует этот файл) и вызывает `scripts/preflight-gpu.sh` либо
   сразу `scripts/compose-up.sh`.
3. `scripts/compose-up.sh` проверяет UUID и выполняет
   фиксированную команду из раздела 9.4. Перед запуском контроллер отдельно
   подтверждает владение картой, отсутствие активной работы и точный image ID.
4. Контроллер подтверждает результат: `docker inspect comfyui` →
   `HostConfig.DeviceRequests[0].DeviceIDs == [COMFYUI_GPU_UUID]`, а
   `docker exec comfyui nvidia-smi --query-gpu=uuid --format=csv,noheader`
   возвращает тот же UUID.
5. Откат/возврат карты: контроллер снова задаёт предыдущий UUID и повторяет
   шаги 2–4. Репозиторий не хранит состояние аренды.

Коды `preflight-gpu.sh` — часть контракта: `0` успех, `2` нет/пусто/формат,
`3` ошибка/отсутствие/неоднозначность инвентаризации, `4` карты нет.

### 9.7. Что пока не проверено

- Физическое переключение между картами не выполнялось и не должно выполняться
  в рамках этой задачи.
- Контейнер не запускался на второй карте: production-контейнеры не
  останавливались и не пересоздавались.
- Успешная валидация `docker compose config` — это проверка конфигурации, а не
  доказательство физического выбора GPU. Физические тесты выполняет архитектор
  на приёмке.
- Не проверялась одновременная аренда/дрейн обеих карт Scheduler-ом.
- CI проверяет синтаксис, контракт обёртки и реальную конфигурацию Compose с синтетическими UUID; не доказывает физический запуск или владение GPU.

### 9.8. Аудит: обход Scheduler через `RAG_ollama`

- Нода `comfyui-ollama` принимает произвольный URL Ollama; по умолчанию —
  `http://127.0.0.1:11434`, но workflow может указать `http://RAG_ollama:11434`.
- Compose намеренно подключает `internal_net`, где имя `RAG_ollama` резолвится,
  поэтому такой вызов технически возможен и идёт напрямую в RAG-контур, минуя
  решение GPU Scheduler и транзакционный контроллер.
- В этой задаче маршрутизация не исправляется. Рекомендация архитектору:
  ограничить сетевой доступ ComfyUI к `RAG_ollama`, ввести аутентификацию или
  запретить произвольные URL в нодах. Это должно решаться на уровне интеграции,
  а не в конфиге образа.