#!/bin/bash
# Run the pipeline notebook over the dataset in smaller chunks.
# The dataset range is swept from START to END in windows of STEP by mutating
# .dataset.start and .dataset.end in the config JSON (set via the CONFIG env
# var; defaults to config.json). All other settings come from the config.
#
# Usage: START=0 STEP=1000 END=5000 nohup ./run_chunked.sh > run_chunked.log 2>&1 &
#        CONFIG=my_config.json START=0 STEP=500 END=13000 ./run_chunked.sh

set -e

CONFIG="${CONFIG:-config.json}"
NOTEBOOK="${NOTEBOOK:-nb/m_datasets/pipeline.ipynb}"

START="${START:-500}"
STEP="${STEP:-1000}"
END="${END:-4500}"

if [ "$STEP" -le 0 ]; then
    echo "STEP must be a positive integer (got '$STEP')." >&2
    exit 1
fi

if [ "$END" -le "$START" ]; then
    echo "END ($END) must be greater than START ($START)." >&2
    exit 1
fi

chunk_start="$START"
while [ "$chunk_start" -lt "$END" ]; do
    chunk_end=$((chunk_start + STEP))
    if [ "$chunk_end" -gt "$END" ]; then
        chunk_end="$END"
    fi

    echo "$(date): Starting chunk [$chunk_start, $chunk_end)"

    tmp="$(mktemp)"
    jq --argjson start "$chunk_start" --argjson end "$chunk_end" \
        '.dataset.start = $start | .dataset.end = $end' \
        "$CONFIG" > "$tmp" && mv "$tmp" "$CONFIG"

    CONFIG="$CONFIG" jupyter nbconvert \
        --to notebook \
        --execute \
        --inplace \
        "$NOTEBOOK"

    echo "$(date): Finished chunk [$chunk_start, $chunk_end)"
    echo ""

    chunk_start="$chunk_end"
done

echo "$(date): All chunks complete."
