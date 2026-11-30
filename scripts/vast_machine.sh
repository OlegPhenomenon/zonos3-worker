# Pin an already checked offer's host on an explicitly configured pool.
# The caller still applies the usual price, GPU, CPU and disk bounds.
if [[ -n ${VAST_MACHINE_ID:-} ]]; then
  if [[ ! $VAST_MACHINE_ID =~ ^[1-9][0-9]*$ ]]; then
    printf '%s\n' 'VAST_MACHINE_ID must be a positive decimal machine ID' >&2
    return 1
  fi
  SEARCH_PARAMS+=" machine_id=$VAST_MACHINE_ID"
fi
