#!/bin/sh
# Run the screening contract checks in an offline, read-only source mount.
set -eu
files="clipzyme/datasets/reaction.py clipzyme/utils/screening.py clipzyme/lightning/clipzyme.py tests/test_screening_io.py tests/test_screening_model.py"
files="$files scripts/checkpoint_smoke.py"
python -m black --check $files
python -m ruff check --no-cache $files
python -m mypy --follow-imports=skip --ignore-missing-imports --cache-dir=/tmp/mypy $files
python -m pytest -q -p no:cacheprovider tests/test_screening_io.py tests/test_screening_model.py
python -c 'from poetry.core.masonry.api import build_wheel; print(build_wheel("/tmp/wheels"))'
