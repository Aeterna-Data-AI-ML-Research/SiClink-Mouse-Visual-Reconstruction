# Rebuilds the local Python environment. Safe to run at any time: does nothing when the environment works.
# Packages come from the copy on the project drive (runs/exp259_overnight/wheels); it is filled from PyPI the first time only.
W=/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp259_overnight/wheels
E="$HOME/Library/Application Support/siclink-env"
L=$HOME/.venvs/siclink
PK="numpy scipy torch pillow scikit-learn pandas matplotlib pyyaml tqdm nbformat nbconvert ipykernel"
if "$L/bin/python" -c "import torch, numpy, scipy" 2>/dev/null; then echo "environment works"; exit 0; fi
B=$HOME/.local/share/uv/python/cpython-3.11.15-macos-aarch64-none/bin/python3.11
[ -x "$B" ] || B=$HOME/.local/bin/python3.11
mkdir -p "$W" "$HOME/.venvs"
[ -x "$E/bin/python" ] || "$B" -m venv "$E" || exit 1
if [ ! -f "$W/complete" ]; then "$E/bin/python" -m pip download -q -d "$W" $PK && touch "$W/complete" || exit 1; fi
find "$W" -name "._*" -delete
"$E/bin/python" -m pip install -q --no-index --find-links "$W" $PK || exit 1
[ -e "$L" ] || ln -s "$E" "$L"
"$L/bin/python" -c "import torch, numpy, scipy, sys; print('ready: python', sys.version.split()[0], 'torch', torch.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'graphics chip', torch.backends.mps.is_available())"
