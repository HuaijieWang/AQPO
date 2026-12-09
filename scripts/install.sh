#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation 'detectron2 @ git+https://github.com/facebookresearch/detectron2.git@247691a1c292654867deb35cabb27f18d75a1363'
if command -v nvcc >/dev/null 2>&1; then
    python setup.py build_ext --inplace
fi
