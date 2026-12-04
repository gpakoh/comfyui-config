#!/usr/bin/env bash
# Проверка COMFYUI_GPU_UUID перед запуском контейнера.
#
# Compose умеет требовать непустое значение (${COMFYUI_GPU_UUID:?...}), но не
# умеет проверять его формат и существование. Этот скрипт закрывает обе
# проверки ДО docker compose up и никогда не подменяет карту молча: при любой
# проблеме он завершается с ненулевым кодом и не запускает контейнер.
#
# Использование:
#   COMFYUI_GPU_UUID=GPU-... scripts/preflight-gpu.sh
#   scripts/preflight-gpu.sh GPU-...
#
# Коды выхода:
#   2 - значение отсутствует, пустое или неверного формата;
#   3 - nvidia-smi недоступен;
#   4 - UUID синтаксически корректен, но такой карты на хосте нет.
set -euo pipefail

uuid="${1:-${COMFYUI_GPU_UUID:-}}"

if [ -z "${uuid}" ]; then
  echo "ERROR: COMFYUI_GPU_UUID не задан или пуст." >&2
  echo "       Укажите полный UUID физической карты, например:" >&2
  echo "       nvidia-smi --query-gpu=index,name,uuid,pci.bus_id --format=csv,noheader" >&2
  exit 2
fi

# Канонический вид nvidia-smi: GPU- + 8-4-4-4-12 hex-групп.
uuid_re='^GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$'
if ! printf '%s\n' "${uuid}" | grep -Eq "${uuid_re}"; then
  echo "ERROR: COMFYUI_GPU_UUID имеет неверный формат: '${uuid}'." >&2
  echo "       Ожидается GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx (как в nvidia-smi)." >&2
  exit 2
fi

nvidia_smi_bin="${NVIDIA_SMI_BIN:-nvidia-smi}"
if ! command -v "${nvidia_smi_bin}" >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi недоступен ('${nvidia_smi_bin}'), проверить UUID невозможно." >&2
  exit 3
fi

if ! "${nvidia_smi_bin}" --query-gpu=uuid --format=csv,noheader 2>/dev/null \
  | tr -d '\r' | grep -Fxq -- "${uuid}"; then
  echo "ERROR: карты с UUID '${uuid}' на этом хосте нет." >&2
  echo "Доступные карты:" >&2
  "${nvidia_smi_bin}" --query-gpu=index,name,uuid,pci.bus_id --format=csv,noheader >&2 || true
  exit 4
fi

echo "OK: ${uuid} присутствует на хосте."
