# Local screening validation

This fork changes screening input handling and result collection. The neural
networks, graph construction, chemical features, training and benchmark code
retain upstream behavior. Existing checkpoint inputs must remain compatible
with the weights used for inference.

The regression suite covers paired, protein-only and reaction-only inputs;
missing or malformed required fields; empty input; duplicate identifiers;
stale graph-cache identities; scalar and single-run dispatcher configuration;
and missing, corrupt or mismatched output artifacts. It uses small CPU tensors
and mocks only pretrained-model loading and protein graph construction.

The pinned Linux runtime is in `.ci/Dockerfile` and `.ci/requirements.lock`.
It retains upstream's pinned scientific versions and records resolved versions
for unpinned packages such as RDKit. Sentry 2.77.0 provides compatibility with
W&B 0.12.19. `sh .ci/check.sh` runs Black, Ruff, Mypy,
43 regression tests and a wheel build. The GitHub workflow runs this command
with read-only source, no network, 4 CPUs and a 3 GiB memory limit.

With this environment installed:

```sh
python -m pytest -q tests/test_screening_io.py tests/test_screening_model.py
python -m black --check clipzyme/datasets/reaction.py clipzyme/utils/screening.py clipzyme/lightning/clipzyme.py tests/test_screening_io.py tests/test_screening_model.py scripts/checkpoint_smoke.py
```

The released-checkpoint check is separate. Prefetch the official CLIPZyme
checkpoint, `esm2_t33_650M_UR50D.pt` and its adjacent contact-regression file.
Verify their recorded hashes before loading. Use an isolated container without
network access, credentials or unrelated host mounts. Mount source and model
assets read-only, provide a new output directory, and bound memory, CPU and
elapsed time externally. The smoke command supports CPU execution:

```sh
PYTHONPATH=. python scripts/checkpoint_smoke.py \
  --checkpoint /models/clipzyme/clipzyme_model.ckpt \
  --esm-dir /models/torch/hub/checkpoints \
  --output /results/new-smoke-run --device cpu
```

This uses the repository's public example fixture. It checks all three modes,
finite normalized embeddings, score agreement with embedding dot products,
batched/single-item agreement, unique IDs and saved-result round trips. The
fixture is not an asserted reaction-enzyme positive. A passing receipt proves
these execution and consistency properties, not catalytic activity or the
published benchmark performance. No new enzyme candidates are nominated.

The recorded local test passed on 6 December 2026 using a 4-CPU, 7 GiB
container with no GPU access. The final run took 163.00 seconds; earlier
runs took 152.68 and 249.10 seconds. These wall times include loading and caching effects
and are not a throughput benchmark. The three paired scores were
0.02086290, 0.02086289 and 0.02323010. They are similarity scores, not activity
probabilities. See [the receipt](checkpoint-validation.json) for versions,
source hashes and the checkpoint SHA256. The official release archive MD5
matched `b441b87e501798910037c88998227247` before extraction.

The actual `scripts/screen.py` reaction-only CLI also completed with CPU-only
access. Its saved 1280-dimensional vector matched the API result. Run that CLI
from a writable output directory because Lightning creates logger files in its
working directory by default; keep the source and checkpoint mounts read-only.

Keep graph caches local and trusted. Cache identity uses structure contents,
sequence and ESM path/size/modification time; it does not hash the full ESM
checkpoint each time. Use separate output directories for separate runs.
Large pretrained checkpoints use the upstream serialization format and must
be loaded only from a verified source inside the isolated runtime.

Do not change scientific featurization merely to reconcile the implementation
with the paper while retaining the same weights. Such a change needs separate
training-provenance review and evaluation.
