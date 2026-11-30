#!/usr/bin/env bash
# Idempotent Vast.ai Serverless setup for the studio-prep worker (endpoint + workergroup), docs/architecture/studio-dub-realtime.md.
# The scoped key cannot create templates, so the workergroup carries the launch command itself (launch_args), as the prod
# zonos3-tts workergroup does. Re-running updates both in place.
#
#   VAST_API_KEY=… scripts/studio_setup.sh <image tag>      e.g. studio-<sha>
# Isolated full-track profile: set VAST_ENDPOINT=draft-prep-<id> and STUDIO_DRAFT_ORIGIN,
# pass the CUDA build's sha256:<digest> instead of a tag. --print-launch makes no API calls.
#
# Pool: stopped workers with the image already pulled are kept as the cache (cold_workers=3, storage-only billing: a stopped worker
# whose host was rented out meanwhile does not come back, and a fresh one takes minutes), up to 3 active.
# A stopped worker is billed for its whole disk (Vast serverless: an inactive worker pays storage). At 80 GB three of them cost
# ~$0.12/h (7 days to 27.11: $4.71 of disk), while a worker used 0.9-1.9 GB besides its 1.5 GB (compressed) image: the
# disk is 24 GB, the stems cache STUDIO_CACHE_GB 10 (a stream window's stems are ~70 MB; the runner keeps its own copy).
# Storage is priced per host ($0.13-0.93 per GB-month seen): storage_cost<=0.3 keeps a stopped 24 GB worker under ~$0.01/h.
set -euo pipefail

die() { printf 'studio_setup.sh: %s\n' "$*" >&2; exit 1; }
TAG="${1:?image tag or digest required}"
[[ $# == 1 || ( $# == 2 && $2 == --print-launch ) ]] || die 'usage: studio_setup.sh TAG_OR_DIGEST [--print-launch]'
IMAGE=ghcr.io/olegphenomenon/zonos3-worker
ENDPOINT_NAME="${VAST_ENDPOINT:-studio-prep}"
VAST_URL=https://console.vast.ai/api/v0
DISK_GB=24
CACHE_GB=10
MAX_DPH="${VAST_MAX_DPH:-0.13}"
[[ $MAX_DPH =~ ^[0-9]+([.][0-9]+)?$ ]] || die 'invalid VAST_MAX_DPH'
image_ref=$IMAGE:$TAG
gpu_names='[RTX_3060,RTX_3060_Ti,RTX_3070,RTX_3070_Ti,RTX_A4000]'
gpu_ram=8
cold_workers=3
max_workers=3
min_cores=12
worker_env="-p 3000:3000 -e STUDIO_CACHE_GB=$CACHE_GB"
if [[ $ENDPOINT_NAME == draft-prep-* || -n ${STUDIO_DRAFT_ORIGIN:-} || $TAG == sha256:* ]]; then
  [[ $ENDPOINT_NAME =~ ^draft-prep(-[a-z0-9][a-z0-9-]*)?$ ]] || die 'use a draft-prep endpoint'
  [[ ${STUDIO_DRAFT_ORIGIN:-} =~ ^https://[A-Za-z0-9.-]+(:[0-9]{1,5})?$ ]] || die 'expected signed media HTTPS origin without a path'
  worker_env+=" -e STUDIO_DRAFT_ORIGIN=$STUDIO_DRAFT_ORIGIN"
  if [[ $TAG == sha256:* ]]; then
    # Experimental CUDA fitter: one dedicated worker, nothing kept stopped.
    [[ $TAG =~ ^sha256:[a-f0-9]{64}$ ]] || die 'invalid image digest'
    image_ref=$IMAGE@$TAG
    gpu_names='[RTX_3090,RTX_A5000,RTX_A6000]'
    gpu_ram=24
    cold_workers=0
    max_workers=1
    worker_env+=" -e STUDIO_DRAFT_FIT_BACKEND=cuda -e STUDIO_DRAFT_CUDA_REQUIRED=1 -e STUDIO_DRAFT_CUDA_TRACE=1"
  else
    # Full-dub pool, apart from studio-prep so a full dub never takes a realtime session's worker. Stopped workers with the
    # image pulled wake in ~15-20 s and pay only for disk; the whole-track mix runs its candidate grids on every core.
    # 30.11, 10:12 standup: Bandit took 42.5 s on an A4000 (32 cores, Japan) and 307.9 s on a 3060 (21 cores, Thailand);
    # the 74-MB speech stem reached the prod host (Lauterbourg, FR) in 45 s from both. Europe, a stronger Ampere card, fast uplink.
    [[ $TAG =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$ ]] || die 'invalid image tag'
    gpu_names='[RTX_3080,RTX_3080_Ti,RTX_3090,RTX_A4000,RTX_A4500,RTX_A5000]'
    cold_workers=${DRAFT_COLD_WORKERS:-2}
    min_cores=24
    MAX_DPH="${VAST_MAX_DPH:-0.3}"
    region="geolocation in ${DRAFT_REGION:-[AT,BE,CH,CZ,DE,DK,FI,FR,GB,IE,IT,LU,NL,NO,PL,SE,SI,SK]} inet_up>=700 "
  fi
else
  [[ $TAG =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$ ]] || die 'invalid image tag'
fi
# Ampere only: on an RTX 4070 (Ada, sm_89, driver 580) the fp16 separator returned NaN on CUDA (the worker now refuses to start then).
# At least 12 CPU cores: the worker also mixes the pieces (the lab's dub_mix.py, up to 3 at once, WPE on 6 processes each); on a
# 6-core instance a piece's channel estimate took 46 s instead of ~12 s.
# Mid-range cards only: the separator and the emotion model are small, a bigger card only costs more.
SEARCH_PARAMS="${region:-}gpu_name in $gpu_names dph_total<=$MAX_DPH \
compute_cap>=860 compute_cap<870 cpu_cores_effective>=$min_cores \
gpu_ram>=$gpu_ram cpu_ram>=16 inet_down>=500 reliability>=0.98 cuda_max_good>=12.4 num_gpus=1 disk_space>=$DISK_GB storage_cost<=0.3 \
verified=true rentable=true rented=false"
source "$(dirname "${BASH_SOURCE[0]}")/vast_machine.sh"
LAUNCH_ARGS="--image $image_ref --env '$worker_env' --disk $DISK_GB --onstart-cmd 'cd /app && exec python3 -u -m studio.vast_worker'"
if [[ ${2:-} == --print-launch ]]; then printf '%s\n' "$LAUNCH_ARGS"; exit 0; fi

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

endpoint_body() {
  jq -n --arg name "$ENDPOINT_NAME" --argjson cold "$cold_workers" --argjson max "$max_workers" '{
    client_id: "me", endpoint_name: $name, min_load: 0, min_cold_load: 0, cold_workers: $cold, max_workers: $max,
    target_util: 0.7, inactivity_timeout: 300, autoscaler_instance: "prod"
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
  jq -n --arg name "$ENDPOINT_NAME" --argjson eid "$endpoint_id" --argjson ram "$gpu_ram" --arg search "$SEARCH_PARAMS" --arg la "$LAUNCH_ARGS" '{
    client_id: "me", endpoint_name: $name, endpoint_id: $eid, search_params: $search, gpu_ram: $ram, launch_args: $la
  }'
}
workergroup_id=$(api GET /workergroups/ -G --data-urlencode client_id=me \
  | jq -r --argjson eid "$endpoint_id" '[.results[]? | select(.endpoint_id == $eid)][0].id // empty')
if [ -n "$workergroup_id" ]; then
  workergroup_body | jq --argjson id "$workergroup_id" '. + {autojob_id: $id}' | send PUT "/workergroups/$workergroup_id/" >/dev/null
else
  workergroup_id=$(workergroup_body | jq '. + {autoscaler_instance: "prod"}' | send POST /workergroups/ | jq -r '.id // empty')
  [ -n "$workergroup_id" ] || die "the workergroup answer has no id"
fi
echo "workergroup: id $workergroup_id"
echo "launch: $LAUNCH_ARGS"
echo "search: $SEARCH_PARAMS"
