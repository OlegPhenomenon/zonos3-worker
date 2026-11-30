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
# The same cards as vast_setup.sh (Zonos needs ~3 GB VRAM; sm_86/89 builds, no Blackwell), near the prod host (Lauterbourg,
# FR): every take is a round trip from it, and on 30.11 the pool woke hosts in Vietnam and Canada. Vast ignored these filters
# as a query string (it recruited an RTX 5070); as a JSON object they hold.
REGION_JSON=${DRAFT_REGION_JSON:-'["AT","BE","CH","CZ","DE","DK","FI","FR","GB","IE","IT","LU","NL","NO","PL","SE","SI","SK"]'}
SEARCH_JSON=$(jq -nc --argjson region "$REGION_JSON" --argjson dph "$MAX_DPH" --argjson ram "$((GPU_RAM_GB * 1000))" '{
  geolocation: {in: $region},
  gpu_name: {in: ["RTX 3060","RTX 3060 Ti","RTX 3070","RTX 3070 Ti","RTX 3080","RTX 3080 Ti","RTX A4000","RTX A4500",
                  "RTX A5000","RTX 4060 Ti","RTX 4070","RTX 4070 Ti","RTX 4000Ada","RTX 3090","RTX 4080","RTX 4090"]},
  dph_total: {lte: $dph}, compute_cap: {gte: 860, lt: 900}, gpu_ram: {gte: $ram}, inet_down: {gte: 500},
  reliability: {gte: 0.98}, cuda_max_good: {gte: 12.4}, num_gpus: {eq: 1}, disk_space: {gte: 16}, storage_cost: {lte: 0.3},
  verified: {eq: true}, rentable: {eq: true}, rented: {eq: false}
}')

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
  jq -n --arg name "$ENDPOINT_NAME" --argjson eid "$endpoint_id" --argjson ram "$GPU_RAM_GB" --argjson search "$SEARCH_JSON" \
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
echo "search: $SEARCH_JSON"
