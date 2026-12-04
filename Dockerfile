FROM nvidia/cuda:12.6.3-devel-ubuntu22.04

# База остаётся 12.6: torch 2.9.0+cu130 привозит собственный CUDA-runtime
# (nvidia-*-cu13 wheels из /wheels), а nvcc из базы нужен только для сборки
# расширений - ускорители ставятся готовыми wheels, компиляции нет.
# Требуемый драйвер CUDA 13 - 580 и выше, на хосте 595.58.03.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Europe/Moscow \
    DEBIAN_FRONTEND=noninteractive \
    PYTHON_VERSION=3.11 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# В jammy-updates/universe пакет python3.11 существует только как 3.11.0~rc1.
# Под этим release candidate компилятор Triton 3.5.0 падает с SIGSEGV в
# ast_to_ttir (до вызова ptxas, без CUDA-контекста), поэтому reduction-ядра
# не собираются. Ставим стабильный 3.11 из deadsnakes.
# software-properties-common после добавления PPA вычищается вместе с
# python3-gi: иначе в образе остаётся pygobject, который требует pycairo и
# роняет pip check. В базовом образе python3-gi не было, так что autoremove
# не задевает ничего нужного.
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get purge -y software-properties-common \
    && apt-get autoremove -y \
    && apt-get update && apt-get install -y --no-install-recommends \
    git wget curl build-essential pkg-config \
    libgl1 libglib2.0-0 ffmpeg \
    python3.11 python3.11-dev python3-pip \
    && rm -rf /var/lib/apt/lists/*

# deadsnakes имеет приоритет выше jammy, поэтому кандидат здесь 3.11.17, а не
# 3.11.0~rc1. Версию проверяем явно: на rc1 Triton 3.5.0 падает с SIGSEGV.
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && python3 -c "import sys; v=sys.version_info[:3]; assert v >= (3,11,17), v; print('SUCCESS: python', '.'.join(map(str,v)))" \
    && python3 -m pip install --upgrade pip setuptools wheel packaging

# Torch 2.9.0 = cu130 build. CUDA_VISIBLE_DEVICES НЕ задаётся здесь - карта
# пробрасывается через device_ids в compose, внутри контейнера она всегда cuda:0.
# Локальный кэш wheels с хоста: сборка не тянет пакеты из сети, если они
# уже лежат на диске. PyPI остаётся доступен как запасной вариант, поэтому
# сборка не сломается, если какого-то пакета в кэше нет.
COPY wheels/ /wheels/
COPY src/ComfyUI/requirements.txt /tmp/comfy-requirements.txt
COPY custom_nodes/ /tmp/nodes/

# Самополняющийся кэш: докачиваем с PyPI только то, чего не хватает,
# и складываем в /wheels. Дальше все установки идут с --no-index, то есть
# полностью с диска. Шаг идемпотентен: если сеть недоступна, наполнение
# просто не произойдёт, а --no-index ниже честно скажет, чего не хватает.
#
# Теги обязательны: без них pip скачает wheels под Python хоста (cp313),
# а образу нужен cp311 — и пакет «есть в каталоге», но не подходит.
RUN set -eu; \
    TAGS="--python-version 311 --implementation cp --abi cp311 \
          --platform manylinux_2_34_x86_64 --platform manylinux_2_35_x86_64 \
          --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 \
          --platform manylinux2014_x86_64 --platform linux_x86_64"; \
    dl() { python3 -m pip download --dest /wheels --only-binary=:all: $TAGS "$@" \
             || echo "WARN: не удалось полностью получить: $*"; }; \
    dl -r /tmp/comfy-requirements.txt; \
    for d in /tmp/nodes/*/; do \
        if [ -f "$d/requirements.txt" ]; then dl -r "$d/requirements.txt"; fi; \
    done; \
    dl opencv-python-headless imageio imageio-ffmpeg scipy pandas matplotlib \
       librosa soundfile pydub rembg onnxruntime-gpu insightface \
       timm ultralytics lpips safetensors sentencepiece; \
    dl "polars==1.35.1" "polars-runtime-compat==1.35.1" "kornia==0.8.1"; \
    echo "WHEELS-CACHE: $(ls /wheels/*.whl | wc -l) wheels"; \
    rm -rf /tmp/comfy-requirements.txt

# torch/torchvision/torchaudio НЕ докачиваем через dl: это local-version сборки
# (+cu130), которых нет на PyPI - они лежат в кэше только с диска.
RUN python3 -m pip install --no-cache-dir --no-index --find-links=/wheels \
    torch==2.9.0+cu130 \
    torchvision==0.24.0+cu130 \
    torchaudio==2.9.0+cu130

# Ускорители под torch 2.9 / cu13, готовые wheels, компиляции нет.
# flash-attn здесь отсутствует осознанно: официальных сборок под
# torch2.9+cp311 не существует (под cp311 потолок cu12torch2.8, все cu13-сборки
# собраны под cp312/cp313). Внимание обслуживает встроенный SDPA-флеш torch,
# на sm_86 он доступен. Откат на 2.7 с flash_attn - в wheels/_torch27/.
COPY wheels/nunchaku-1.2.1+cu13.0torch2.9-cp311-cp311-linux_x86_64.whl /tmp/wheels/
RUN python3 -m pip install --no-cache-dir --no-deps /tmp/wheels/*.whl \
    && rm -rf /tmp/wheels

# Ядро ComfyUI (последняя версия) + ноды.
# Исходники ComfyUI копируются в образ (в рантайме /app перекрывается
# томом /media/confyui/src, но при сборке нужен полный код и requirements.txt).
WORKDIR /app
COPY src/ComfyUI/ /app/

# custom_nodes монтируются через volume, поэтому git может ругаться на ownership
# при обновлении нод через ComfyUI-Manager. Разрешаем директории явно.
# Перечисляем конкретные пути: глобус '*' git config не раскрывает.
RUN git config --global --add safe.directory /app \
    && for d in ComfyUI-Manager ComfyUI-nunchaku rgthree-comfy ComfyUI-Crystools; do \
         git config --global --add safe.directory "/app/custom_nodes/$d"; \
       done

# Кастомные ноды НЕ клонируются здесь: они лежат на хосте в
# /media/confyui/custom_nodes и монтируются через compose в /app/custom_nodes.
# Если клонировать их в образ, том их перекроет и ноды не появятся.
# Зависимости нод ставим по requirements.txt с хоста.

# Ядро ComfyUI
WORKDIR /app
RUN python3 -m pip install --no-cache-dir --no-index --find-links=/wheels -r requirements.txt

# Зависимости кастомных нод - с хоста, если ноды уже смонтированы.
# На этапе сборки тома нет, поэтому берём из локальной копии.
RUN cd /tmp/nodes && for d in */; do \
      if [ -f "$d/requirements.txt" ]; then \
        echo ">>> installing deps for $d"; \
        python3 -m pip install --no-cache-dir --no-index --find-links=/wheels -r "$d/requirements.txt"; \
      fi; \
    done; \
    rm -rf /tmp/nodes

# Дополнительные инструменты для видео/аудио/лица.
# facexlib здесь НЕ ставим: одноимённый пакет на PyPI - пустышка, реальный
# ставится отдельным шагом ниже. filterpy - зависимость facexlib, тоже там.
RUN python3 -m pip install --no-cache-dir --no-index --find-links=/wheels \
    opencv-python-headless imageio imageio-ffmpeg \
    scipy pandas matplotlib kornia \
    librosa soundfile pydub \
    rembg onnxruntime-gpu insightface timm \
    ultralytics lpips safetensors sentencepiece

# Пин polars: на этом хосте CPU Intel Xeon X5690 (Westmere) - БЕЗ AVX.
# polars-runtime-32 >=1.36 собран под AVX и даёт "Illegal instruction" при
# импорте (_plr.py -> rt_32). polars-runtime-compat - официальный shim для
# старых CPU, как в проверенном conda-окружении.
# Тянется ultralytics, который ComfyUI сам по себе не требует.
RUN python3 -m pip install --no-cache-dir --no-index --find-links=/wheels "polars==1.35.1" "polars-runtime-compat==1.35.1"

# Пин kornia: 0.8.3 падает с Segmentation fault в torch.jit._script при импорте
# kornia.geometry.epipolar.essential (баг torchscript в kornia>=0.8.2). Пин
# остаётся и на torch 2.9: причина в kornia, а не в версии torch.
# ComfyUI просит лишь kornia>=0.7.1, поэтому 0.8.1 - в пределах требований.
# Пин ставится ПОСЛЕ extras, иначе extras переустановит kornia на 0.8.3.
RUN python3 -m pip install --no-cache-dir --no-index --find-links=/wheels "kornia==0.8.1"

# facexlib: одноимённый пакет на PyPI - ЗАГЛУШКА. facexlib 0.1.1 весит 3 KB и
# содержит ноль .py файлов, только dist-info, поэтому `import facexlib` падает
# с ModuleNotFoundError при формально установленном пакете. Настоящий facexlib
# 0.3.0 публикуется только в git-репозитории xinntao/facexlib; его wheel собран
# заранее и лежит в /wheels рядом с остальными.
# Без него nunchaku/pipeline/pipeline_flux_pulid.py падает на строке
# `from facexlib.parsing import init_parsing_model`, и четыре ноды
# NunchakuPulidApply, NunchakuPulidLoader, NunchakuPuLIDLoaderV2 и
# NunchakuFluxPuLIDApplyV2 не импортируются вообще.
# filterpy обязателен: facexlib/__init__.py тянет .tracking -> kalman_tracker.py
# -> filterpy.kalman. На PyPI filterpy только sdist (.zip), поэтому --only-binary
# его никогда не возьмёт; wheel 1.4.5 тоже собран заранее.
# Ставим --no-deps: остальные зависимости facexlib (numpy, Pillow, scipy, torch,
# torchvision, tqdm, numba) в образе уже есть, а opencv-python из его
# requirements трогать нельзя - в образе намеренно opencv-python-headless.
# Этот шаг идёт ПОСЛЕ requirements.txt нод, иначе requirements ComfyUI-nunchaku
# («facexlib», «opencv-python») снова поставит пустышку.
#
# Явный COPY + установка по прямому пути вместо --find-links: на прошлой сборке
# общий `COPY wheels/ /wheels/` не дал pip увидеть facexlib 0.3.0 — в /wheels
# остался только 0.1.1, который притащили requirements ComfyUI-nunchaku, и билд
# падал с «No matching distribution found for facexlib==0.3.0», хотя wheel на
# хосте лежит и pip его там находит (проверено отдельно). Приём взят из
# Dockerfile.overlay, где он уже отработал. Проверка ниже валит билд сразу,
# если в /wheels нет обязательных wheels, а не через час на pip.
COPY wheels/facexlib-0.3.0-py3-none-any.whl wheels/filterpy-1.4.5-py3-none-any.whl /wheels/
RUN set -eu; \
    for pat in 'torch-2.9.0+cu130-cp311*' 'torchvision-0.24.0+cu130-cp311*' \
               'torchaudio-2.9.0+cu130-cp311*' 'triton-3.5.0-cp311*' \
               'nunchaku-1.2.1+cu13.0torch2.9-cp311*' \
               'xformers-0.0.33-cp39-abi3-manylinux_2_28_x86_64.whl' \
               'facexlib-0.3.0-py3-none-any.whl' 'filterpy-1.4.5-py3-none-any.whl'; do \
      ls /wheels/$pat >/dev/null 2>&1 || { echo "MISSING WHEEL: $pat"; exit 1; }; \
    done; \
    echo "OK: обязательные wheels на месте, всего $(ls /wheels/*.whl | wc -l)"
RUN python3 -m pip install --no-cache-dir --no-deps /wheels/facexlib-0.3.0-py3-none-any.whl \
    && python3 -m pip install --no-cache-dir --no-deps /wheels/filterpy-1.4.5-py3-none-any.whl

# xformers 0.0.33 - единственная версия, собранная под torch 2.9: у неё в
# METADATA ровно torch==2.9.0 (0.0.34 и 0.0.35 идут на 2.10, 0.0.31 на 2.7.1).
# Wheel abi3 (cp39-abi3), поэтому подходит под cp311, и линкуется против
# libcudart.so.13, то есть это именно сборка под cu130.
# Ставим --no-deps, чтобы pip не дёрнул torch и не сломал наш +cu130.
# Внимание: наличие xformers само по себе ничего не меняет - attention
# включается флагом --use-xformers в docker-compose.yml, и по умолчанию
# ComfyUI остаётся на встроенном SDPA. Численно проверено вручную на этой
# машине: memory_efficient_attention сходится с float64-эталоном на
# раскладке (B, S, H, D) с точностью 1.7e-6 в fp32 и 0.2% в bf16.
RUN python3 -m pip install --no-cache-dir --no-deps \
    /wheels/xformers-0.0.33-cp39-abi3-manylinux_2_28_x86_64.whl

# Проверка на этапе сборки: билд упадёт, если ускорители не совпали по ABI.
RUN python3 -c "\
import torch, triton, nunchaku; \
print('torch', torch.__version__, '| cuda', torch.version.cuda); \
print('triton', triton.__version__); \
print('nunchaku OK'); \
assert torch.version.cuda.startswith('13.'), 'expected cu13 for torch 2.9 / nunchaku cu13'; \
print('SUCCESS: accelerators alive')"

# Регрессии, ломающие старт целиком: ломаем билд на них.
RUN python3 -c "\
from kornia.geometry.epipolar import essential; \
import kornia; \
print('SUCCESS: kornia', kornia.__version__, 'imports without segfault')"

# polars-runtime-32 без AVX даёт Illegal instruction: ловим на этапе сборки.
# Строго однострочная запись: внутри `python3 -c "..."` перенос через `\` не
# убирает отступы следующей строки, и python получает лишние пробелы —
# IndentationError ещё до импорта. Так уже написаны проверки kornia/ускорителей.
RUN python3 -c "import polars; print('SUCCESS: polars', polars.__version__, 'imports on AVX-less CPU')"

# shim-пакет pynvml 13.x - чистый редиректор: он ставит _pynvml_redirector.pth,
# который перехватывает `import pynvml` и печатает FutureWarning. Сам модуль
# лежит в nvidia-ml-py (он и есть требуемая зависимость ultralytics), поэтому
# достаточно убрать именно shim - код и NVML продолжают работать.
# Симптом в логах был: "FutureWarning: The pynvml package is deprecated" при
# каждом старте, источник - torch/cuda/__init__.py:61 (import pynvml).
RUN python3 -m pip uninstall -y pynvml \
    && python3 -m pip install --no-cache-dir --no-index --find-links=/wheels --force-reinstall --no-deps nvidia-ml-py==13.615.71 \
    && python3 -c "import pynvml, torch; assert torch.cuda._HAS_PYNVML; print('SUCCESS: pynvml shim removed, NVML from', pynvml.__file__)" \
    && python3 -m pip check

# Кэш wheels больше не нужен — удаляем, чтобы слой не раздувал образ.
# Именно здесь, а не сразу после установки facexlib: шаг с pynvml выше ставит
# nvidia-ml-py через --find-links=/wheels, и при раннем «rm -rf /wheels» он
# падает с «Location '/wheels' is ignored ... No matching distribution found».
RUN rm -rf /wheels

# facexlib не должен оказаться пустышкой с PyPI, а символ, который импортирует
# nunchaku, - обязан существовать. Иначе четыре PuLID-ноды молча выпадают.
# Проверка строго однострочная: python3 -c с `\` переносами после Dockerfile
# получает отступы и падает с IndentationError ещё до импорта.
RUN python3 -c "from facexlib.parsing import init_parsing_model; import facexlib, filterpy; print('SUCCESS: facexlib', facexlib.__version__, '| filterpy', filterpy.__version__, '| init_parsing_model', init_parsing_model.__name__)"

# Пакетная целостность - ломаем билд при конфликте зависимостей.
RUN python3 -m pip check

# xformers обязан импортироваться и видеть тот torch, под который собран.
# Численную проверку attention на GPU в сборке не сделать (docker build не
# получает GPU), она выполнена вручную на этой машине.
RUN python3 -c "import xformers, torch; print('SUCCESS: xformers', xformers.__version__, '| torch', torch.__version__)"

# Регрессия-guard: компилятор Triton обязан собирать reduction-ядро.
# Именно на этом падал Python 3.11.0~rc1 из jammy universe (SIGSEGV в
# ast_to_ttir). Проверка намеренно обходится без GPU и без CUDA-контекста:
# цель здесь — сам фронтенд Triton, поэтому целевое устройство задаётся
# явно (sm_86), а численная корректность проверяется вручную на машине.
COPY Docker/smoke_triton.py /tmp/smoke_triton.py
RUN python3 /tmp/smoke_triton.py && rm -f /tmp/smoke_triton.py

WORKDIR /app
ENV PYTHONPATH=/app
EXPOSE 8188

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=5 \
    CMD python3 -c "import urllib.request; r=urllib.request.urlopen('http://127.0.0.1:8188/system_stats', timeout=5); assert r.status==200" || exit 1

CMD ["python3", "main.py", "--listen", "0.0.0.0", "--port", "8188"]
