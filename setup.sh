#!/bin/bash
# Clone LastOPD at the pinned commit into ./LastOPD and apply patches/0001-0033 with git am.
# ./setup.sh c1 ctl er shuf also builds the variant trees LastOPD-c1 (joint MOPD with mixed batches), LastOPD-ctl (random-direction
# control), LastOPD-er (rehearsal on stored or self-generated responses, with the rehearsal-step scale) and LastOPD-shuf (hidden-state
# targets shuffled over positions): 0001-0033 plus the patches in patches/<variant>/.
# LASTOPD_URL overrides the clone source (for example a local mirror), LASTOPD the target directory.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PIN=0e4cbc6e925825bb0f9430f0187d4726786829cd
URL=${LASTOPD_URL:-https://github.com/Muyiiiii/LastOPD}
DST=${LASTOPD:-$HERE/LastOPD}
git config --get user.email >/dev/null 2>&1 || export GIT_COMMITTER_NAME=setup GIT_COMMITTER_EMAIL=setup@localhost
shopt -s nullglob
base=("$HERE"/patches/*.patch)

build() {  # tree branch patch...
    local tree=$1 branch=$2
    shift 2
    git -C "$tree" cat-file -e "$PIN^{commit}" 2>/dev/null || git -C "$tree" fetch -q origin
    git -C "$tree" checkout -q -B "$branch" "$PIN"
    [ $# -eq 0 ] || git -C "$tree" am -q --3way "$@"
    echo "$tree $(git -C "$tree" rev-parse --short HEAD) = ${PIN:0:7} + $# patches"
}

[ -d "$DST/.git" ] || git clone -q "$URL" "$DST"
build "$DST" latent_mopd "${base[@]}"
for v in "$@"; do
    case "$v" in c1|ctl|er|shuf) ;; *) echo "unknown variant $v (c1, ctl, er or shuf)"; exit 1 ;; esac
    extra=("$HERE"/patches/"$v"/*.patch)
    [ -d "$DST-$v/.git" ] || git clone -q "$DST" "$DST-$v"
    build "$DST-$v" "latent_mopd_$v" "${base[@]}" "${extra[@]}"
done
