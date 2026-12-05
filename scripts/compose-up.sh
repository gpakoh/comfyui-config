#!/usr/bin/env bash
# Host-controller entrypoint. Does NOT grant GPU ownership or drain work.
# Only the fixed MiniMax override and optional force recreation are accepted.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(dirname "$script_dir")"
files=(-f docker-compose.yml)
up_args=()
if [[ "${1:-}" == -f && "${2:-}" == docker-compose.minimax.yml ]]; then
  files+=(-f docker-compose.minimax.yml)
  shift 2
fi
if [[ "${1:-}" == -- && "${2:-}" == --force-recreate ]]; then
  up_args+=(--force-recreate)
  shift 2
fi
if (( $# != 0 )); then
  echo 'ERROR: allowed arguments: [-f docker-compose.minimax.yml] [-- --force-recreate]' >&2
  exit 2
fi
# Require explicit environment, not .env fallback. Ignore Compose project/
# file/env selection knobs; the controller owns the trusted Docker context.
"${script_dir}/preflight-gpu.sh"
cd "$repo_root"
export COMPOSE_REMOVE_ORPHANS=false
exec docker compose --env-file /dev/null -p confyui "${files[@]}" \
  up -d --no-build --pull never --no-deps "${up_args[@]}" comfyui
