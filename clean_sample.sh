#!/bin/bash
# Clean the sample output folder: delete all CSV files and every all_possible*
# file beneath it. Everything else (directory structure, pkl/other artifacts
# that are not all_possible*) is left in place.
#
# Safe by default: performs a DRY RUN and only lists what would be deleted.
# Pass --force (or set FORCE=1) to actually delete.
#
# Usage:
#   ./clean_sample.sh              # dry run, lists matches
#   ./clean_sample.sh --force      # actually delete
#   SAMPLE_DIR=sample ./clean_sample.sh --force

set -e

SAMPLE_DIR="${SAMPLE_DIR:-sample}"

FORCE=0
if [ "${FORCE:-0}" = "1" ]; then
    FORCE=1
fi
for arg in "$@"; do
    case "$arg" in
        -f|--force) FORCE=1 ;;
        *) echo "Unknown argument: $arg" >&2; exit 1 ;;
    esac
done

if [ ! -d "$SAMPLE_DIR" ]; then
    echo "Sample directory '$SAMPLE_DIR' does not exist." >&2
    exit 1
fi

# Match: any *.csv, or any file whose name starts with 'all_possible'.
find_expr=( "$SAMPLE_DIR" -type f \( -name '*.csv' -o -name 'all_possible*' \) )

count="$(find "${find_expr[@]}" | wc -l)"

if [ "$count" -eq 0 ]; then
    echo "Nothing to delete in '$SAMPLE_DIR'."
    exit 0
fi

if [ "$FORCE" -eq 1 ]; then
    find "${find_expr[@]}" -print -delete
    echo "Deleted $count file(s) from '$SAMPLE_DIR'."
else
    echo "DRY RUN — the following $count file(s) would be deleted from '$SAMPLE_DIR':"
    find "${find_expr[@]}" -print
    echo ""
    echo "Re-run with --force to delete."
fi
