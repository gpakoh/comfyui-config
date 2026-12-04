# Временный слой для A/B-теста SageAttention против xFormers.
#
# Статус на 2026-10-05: НЕ СОБИРАЕТСЯ по умолчанию и не применяется.
# Образ comfyui:local-sage-2.2.0 и compose-override'ы к нему удалены —
# видеокарта RTX 3090 (sm_86, Ampere), а выигрыш SageAttention 2.x приходит
# на Blackwell (FP8/FP4). Файл оставлен как рецепт на случай пересборки.
#
# Базовый образ НЕ пересобирается целиком: Dockerfile добавляет ровно один
# слой с установленным sageattention. Причина — docker compose --force-recreate
# создаёт новый контейнер из образа, и pip-установка, сделанная вручную внутри
# работающего контейнера, при пересоздании исчезает. Без этого слоя override
# поднимал бы ComfyUI с --use-sage-attention, но без самого пакета.
#
# Ставим --no-deps: sageattention 2.2.0 не декларирует Requires-Dist, а его
# setup.py при установке подтянул бы pinned torch/triton из контекста сборки и
# сломал работающий CUDA 13.0 стек.
#
# Сборка (контекст — корень /media/confyui, нужен только один wheel):
#   docker build -f Docker/Dockerfile.sage -t comfyui:local-sage-2.2.0 .

FROM comfyui:local

# Имя wheel не переименовываем: pip разбирает его по PEP 427
# (name-version-pytag-abitag-platformtag.whl) и отвергает файл с другим
# числом частей — "Invalid wheel filename".
COPY wheels/sageattention-2.2.0-cp311-cp311-linux_x86_64.whl /tmp/

RUN python3 -m pip install --no-cache-dir --no-deps \
      /tmp/sageattention-2.2.0-cp311-cp311-linux_x86_64.whl \
 && rm -f /tmp/sageattention-2.2.0-cp311-cp311-linux_x86_64.whl \
 && python3 -m pip check \
 && python3 -c "import importlib.metadata as md; \
import sageattention.core as c; \
print('sageattention', md.version('sageattention')); \
print('sageattn_qk_int8_pv_fp16_triton', hasattr(c, 'sageattn_qk_int8_pv_fp16_triton'))"