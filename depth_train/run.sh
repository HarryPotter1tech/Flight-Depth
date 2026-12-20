#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="$ROOT/depth/.venv/bin/python"
SESSION="depth"

export NO_ALBUMENTATIONS_UPDATE=1

if [[ "${1:-}" == "tmux" ]]; then
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        echo "tmux session already exists: $SESSION"
        exit 1
    fi
    mkdir -p "$ROOT/checkpoints"
    tmux new-session -d -s "$SESSION" -c "$ROOT" \
        "$PY main.py 2>&1 | tee -a '$ROOT/checkpoints/train.log'"
    echo "started tmux session: $SESSION"
    echo "attach: tmux attach -t $SESSION"
    echo "log: tail -f $ROOT/checkpoints/train.log"
    exit 0
fi

cd "$ROOT"
exec "$PY" main.py "$@"
