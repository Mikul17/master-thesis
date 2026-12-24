#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${BRATS_WORK:?Set BRATS_WORK}"
name=brats-spatial
mode=full
while (($#)); do
    case "$1" in
        --campaign) name=${2:?Campaign name required}; shift 2 ;;
        --smoke) mode=smoke; shift ;;
        -h|--help) echo "Usage: bash scripts/wcss_status.sh [--campaign NAME] [--smoke]"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
[[ "$name" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}$ ]] || exit 2
campaign="$BRATS_WORK/wcss/$name/$mode"
"$BRATS_WORK/venv/bin/python" -m src.utils.wcss_status "$campaign"
printf '\nProject disk usage (not filesystem quota):\n'
du -sh "$BRATS_WORK"
