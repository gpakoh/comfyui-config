#!/usr/bin/env bash
# Безопасный запуск ComfyUI: сначала preflight COMFYUI_GPU_UUID, затем
# docker compose up без сборки и без скачивания образа.
#
# Примеры:
#   COMFYUI_GPU_UUID=GPU-... scripts/compose-up.sh
#   COMFYUI_GPU_UUID=GPU-... scripts/compose-up.sh -f docker-compose.minimax.yml
#   COMFYUI_GPU_UUID=GPU-... scripts/compose-up.sh -- --force-recreate
#
# Всё до `--` — глобальные опции docker compose (например -f override.yml).
# Всё после `--` — опции команды `up` (например --force-recreate).
#
# Скрипт НЕ выполняет физическое переключение GPU и не останавливает другие
# сервисы. Он лишь проверяет, что выбранная карта существует, и передаёт
# управление compose. Аренда GPU — ответственность внешнего контроллера
# infra-quart (см. README, раздел про интеграционный контракт).
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(dirname "${script_dir}")"

compose_args=()
up_args=()
seen_separator=0
for arg in "$@"; do
  if [ "${seen_separator}" -eq 0 ] && [ "${arg}" = "--" ]; then
    seen_separator=1
    continue
  fi
  if [ "${seen_separator}" -eq 1 ]; then
    up_args+=("${arg}")
  else
    compose_args+=("${arg}")
  fi
done

"${script_dir}/preflight-gpu.sh"
cd "${repo_root}"
exec docker compose -f docker-compose.yml "${compose_args[@]}" \
  up -d --no-build --pull never "${up_args[@]}" comfyui
