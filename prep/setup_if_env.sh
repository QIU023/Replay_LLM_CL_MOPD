#!/bin/bash
# Separate venv for instruction-following scoring (Python 3.12, uv): IFBench (with the classic IFEval verifiers) at a pinned commit,
# the package versions of requirements/if-freeze.txt and the NLTK data of nltk_data commit 550b662, checked by sha256.
# Writes $DATA_DIR/if_env.json, which eval/score.py reads to run eval/if_score.py in this venv.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ROOT=${ROOT:-$HERE}
V=${IF_VENV:-$ROOT/.venv_if}
DATA_DIR=${DATA_DIR:-$ROOT/data/latent_mopd/eval}
COMMIT=1c40f0c10d9b5c5c2f10a175a28007ebb64f7f4d
NLTK_URL=https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages
uv venv --python 3.12 "$V"
V=$(cd "$V" && pwd)
uv pip install --python "$V/bin/python" -r "$HERE/requirements/if-freeze.txt"
rm -rf "$V/IFBench"
git clone -q https://github.com/allenai/IFBench "$V/IFBench"
git -C "$V/IFBench" checkout -q "$COMMIT"
mkdir -p "$V/nltk_data" "$DATA_DIR"
while read -r sum pkg; do
    dir="$V/nltk_data/$(dirname "$pkg")"
    zip="$dir/$(basename "$pkg")"
    mkdir -p "$dir"
    curl -sfL -o "$zip" "$NLTK_URL/$pkg"
    echo "$sum  $zip" | sha256sum -c --quiet
    "$V/bin/python" -m zipfile -e "$zip" "$dir"
done <<'EOF'
51c3078994aeaf650bfc8e028be4fb42b4a0d177d41c012b6a983979653660ec tokenizers/punkt.zip
e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106 tokenizers/punkt_tab.zip
48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b corpora/stopwords.zip
6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b taggers/averaged_perceptron_tagger_eng.zip
EOF
(cd "$V/IFBench" && NLTK_DATA="$V/nltk_data" "$V/bin/python" -c "import evaluation_lib; from ifbench import instructions_registry; print('IF venv ready,', len(instructions_registry.INSTRUCTION_DICT), 'instructions')")
"$V/bin/python" - "$V" "$DATA_DIR/if_env.json" <<'EOF'
import json, sys
v, out = sys.argv[1:]
json.dump({"python": f"{v}/bin/python", "ifbench_dir": f"{v}/IFBench", "nltk_data": f"{v}/nltk_data"}, open(out, "w"))
print("wrote", out)
EOF
