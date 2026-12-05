#!/usr/bin/env bash
# Validate the full physical GPU UUID and a successful host inventory.
# 2 invalid input; 3 inventory unavailable/failed; 4 UUID absent.
set -euo pipefail
if (( $# > 1 )); then exit 2; fi
uuid="${1-${COMFYUI_GPU_UUID:-}}"
uuid_re='^GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$'
if [[ ! "$uuid" =~ $uuid_re ]]; then
  echo 'ERROR: COMFYUI_GPU_UUID must be one full GPU UUID.' >&2
  exit 2
fi
# Do not interpret a driver failure as an absent device, or accept a
# matching partial inventory from a failed command.
if ! inventory=$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>/dev/null); then
  echo 'ERROR: GPU inventory unavailable.' >&2
  exit 3
fi
if [[ -z "$inventory" ]]; then
  echo 'ERROR: GPU inventory empty.' >&2
  exit 3
fi
found=0
while IFS= read -r entry; do
  entry="${entry%$'\r'}"
  if [[ ! "$entry" =~ $uuid_re ]]; then
    echo 'ERROR: Invalid GPU inventory.' >&2
    exit 3
  fi
  if [[ "$entry" == "$uuid" ]]; then
    found=$((found + 1))
  fi
done <<< "$inventory"
if (( found == 0 )); then
  echo 'ERROR: GPU UUID not found.' >&2
  exit 4
fi
if (( found != 1 )); then
  echo 'ERROR: Ambiguous GPU inventory.' >&2
  exit 3
fi
printf 'OK: %s\n' "$uuid"
