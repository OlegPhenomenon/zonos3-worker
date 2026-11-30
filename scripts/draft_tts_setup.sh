#!/usr/bin/env bash
# Idempotent Vast.ai Serverless pool for the full-dub Zonos takes (endpoint + workergroup), apart from zonos3-tts so a full dub's
# burst of takes never queues the old /zonos/tts path, the extensions and the realtime studio behind it.
# It runs exactly the image and launch command of the zonos3-tts workergroup (read from Vast), so both pools speak one API.
#
#   VAST_API_KEY=… scripts/draft_tts_setup.sh
#
# Pool: stopped workers with the image pulled are the cache (storage-only billing, ~15-20 s wake); a 10-min video needs about
# 210 GPU-seconds of generation, spread over max_workers at once.
set -euo pipefail

die() { printf 'draft_tts_setup.sh: %s\n' "$*" >&2; exit 1; }
SOURCE_ENDPOINT=zonos3-tts
ENDPOINT_NAME="${VAST_ENDPOINT:-draft-tts}"
VAST_URL=https://console.vast.ai/api/v0
COLD_WORKERS="${DRAFT_COLD_WORKERS:-3}"
MAX_WORKERS="${DRAFT_MAX_WORKERS:-3}"
GPU_RAM_GB=8
MAX_DPH="${VAST_MAX_DPH:-0.15}"
[[ $MAX_DPH =~ ^[0-9]+([.][0-9]+)?$ ]] || die 'invalid VAST_MAX_DPH'
[[ $COLD_WORKERS =~ ^[0-9]+$ && $MAX_WORKERS =~ ^[1-9][0-9]*$ ]] || die 'invalid worker counts'
[[ $ENDPOINT_NAME != "$SOURCE_ENDPOINT" ]] || die 'the full-dub pool must not be zonos3-tts'
# The same cards as vast_setup.sh (Zonos needs ~3 GB VRAM; sm_86/89 builds), near the prod host (Lauterbourg, FR): every take is a
# round trip from it, and on 30.11 the pool woke hosts in Vietnam and Canada.
SEARCH_PARAMS="geolocation in ${DRAFT_REGION:-[AT,BE,CH,CZ,DE,DK,FI,FR,GB,IE,IT,LU,NL,NO,PL,SE,SI,SK]} \
gpu_name in [RTX_3060,RTX_3060_Ti,RTX_3070,RTX_3070_Ti,RTX_3080,RTX_3080_Ti,RTX_A4000,RTX_A4500,\
RTX_A5000,RTX_4060_Ti,RTX_4070,RTX_4070_Ti,RTX_4000Ada,RTX_3090,RTX_4080,RTX_4090] dph_total<=$MAX_DPH \
compute_cap>=860 compute_cap<900 gpu_ram>=$GPU_RAM_GB inet_down>=500 reliability>=0.98 cuda_max_good>=12.4 num_gpus=1 \
disk_space>=16 storage_cost<=0.3 verified=true rentable=true rented=false"

for c in curl jq; do command -v "$c" >/dev/null || die "$c not found"; done
[ -n "${VAST_API_KEY:-}" ] || die "missing env VAST_API_KEY"

api() {
  local method=$1 path=$2 out code msg
  shift 2
  out=$(mktemp)
  code=$(curl -sS -o "$out" -w '%{http_code}' -X "$method" \
    -H @<(printf 'Authorization: Bearer %s\n' "$VAST_API_KEY") "$@" "$VAST_URL$path") \
    || { rm -f "$out"; die "$method $path: request failed"; }
  if [[ "$code" != 2* ]]; then
    msg=$(jq -r '.msg // .error // .detail // empty' "$out" 2>/dev/null || true)
    rm -f "$out"
    die "$method $path: HTTP $code${msg:+: $msg}"
  fi
  cat "$out"
  rm -f "$out"
}
send() { api "$1" "$2" -H 'Content-Type: application/json' --data-binary @-; }

groups=$(api GET /workergroups/ -G --data-urlencode client_id=me)
LAUNCH_ARGS=$(jq -r --arg name "$SOURCE_ENDPOINT" '[.results[]? | select(.endpoint_name == $name)][0].launch_args // empty' <<<"$groups")
[ -n "$LAUNCH_ARGS" ] || die "no $SOURCE_ENDPOINT workergroup with launch_args to copy"

endpoint_body() {
  jq -n --arg name "$ENDPOINT_NAME" --argjson cold "$COLD_WORKERS" --argjson max "$MAX_WORKERS" '{
    client_id: "me", endpoint_name: $name, min_load: 0, min_cold_load: 0, cold_workers: $cold, max_workers: $max,
    target_util: 0.7, inactivity_timeout: 120, autoscaler_instance: "prod"
  }'
}
endpoint_id=$(api GET /endptjobs/ -G --data-urlencode client_id=me \
  | jq -r --arg name "$ENDPOINT_NAME" '[.results[]? | select(.endpoint_name == $name)][0].id // empty')
if [ -n "$endpoint_id" ]; then
  endpoint_body | jq --argjson id "$endpoint_id" '. + {endptjob_id: $id}' | send PUT "/endptjobs/$endpoint_id/" >/dev/null
else
  endpoint_id=$(endpoint_body | send POST /endptjobs/ | jq -r '.result // empty')
  [ -n "$endpoint_id" ] || die "the endpoint answer has no id"
fi
echo "endpoint $ENDPOINT_NAME: id $endpoint_id"

workergroup_body() {
  jq -n --arg name "$ENDPOINT_NAME" --argjson eid "$endpoint_id" --argjson ram "$GPU_RAM_GB" --arg search "$SEARCH_PARAMS" \
    --arg la "$LAUNCH_ARGS" '{
    client_id: "me", endpoint_name: $name, endpoint_id: $eid, search_params: $search, gpu_ram: $ram, launch_args: $la
  }'
}
workergroup_id=$(jq -r --argjson eid "$endpoint_id" '[.results[]? | select(.endpoint_id == $eid)][0].id // empty' <<<"$groups")
if [ -n "$workergroup_id" ]; then
  workergroup_body | jq --argjson id "$workergroup_id" '. + {autojob_id: $id}' | send PUT "/workergroups/$workergroup_id/" >/dev/null
else
  workergroup_id=$(workergroup_body | jq '. + {autoscaler_instance: "prod"}' | send POST /workergroups/ | jq -r '.id // empty')
  [ -n "$workergroup_id" ] || die "the workergroup answer has no id"
fi
echo "workergroup: id $workergroup_id"
echo "launch: $LAUNCH_ARGS"
echo "search: $SEARCH_PARAMS"
