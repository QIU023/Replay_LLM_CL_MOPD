#!/bin/bash
# Joint references of the three-stage prefix (math, code, logic at once, 62 steps from the student): MOPD-style token channel only (token_only) and Latent-MOPD (latent_mopd). Usage: run/cells.sh <cell> [extra hydra args]
set -euo pipefail
CELL=${1:?cell}
shift
S=$(dirname "${BASH_SOURCE[0]}")
case "$CELL" in
  token_only)  ENV=(MODE=token_only) ;;
  latent_mopd) ENV=(MODE=combined REP_LAYERS=lastN_3 REP_POSITIONS=all REP_COEF=1 CROSSFADE=10 PACK=24576) ;;
  *) echo "unknown cell $CELL"; exit 1 ;;
esac
env "${ENV[@]}" RUN_NAME=${RUN_NAME:-$CELL} bash "$S/train.sh" "$@"
