# Dependency strategy

Use CPython 3.12. The core lock is deliberately empty because mandatory Python dependencies are all standard-library modules. The release was exercised with CPython 3.12.14 on Windows. The existing Odin interpreter was previously reported as 3.12.3. Verify on that host. The GPU baseline uses the site-provided Linux libcuda.so.1 driver and its PTX compiler. Device tests gate real measurements. Do not install a system driver.

Optional groups in `pyproject.toml` are separate. No tested third-party lock could be resolved on the authoring machine. The optional groups are installation specifications and need a verified lock on the target platform. The CPU core works without them. The container runs the standard-library evaluation, with no model or hardware bundled.

## Preparing an approved environment

On an approved preparation machine or in an authorized environment on the cluster, use a recent uv capable of project extras. The original project ignores private/ and .venv/. Preserve the working environment. These commands illustrate a separate review environment and do not belong inside inference jobs.

```bash
umask 077
export UV_CACHE_DIR="$PWD/private/uv-cache"
export UV_PROJECT_ENVIRONMENT="$PWD/private/optional-env"
"$HOME/.local/bin/uv" lock --python .venv/bin/python
"$HOME/.local/bin/uv" sync --frozen --extra graph --extra api --extra test --python .venv/bin/python
"$PWD/private/optional-env/bin/python" -B -m unittest discover -s tests -v
```

Only run that test line on a workstation or within a permitted CPU allocation. For a licensed local model setup include `--extra inference` in the sync. The candidate CUDA 12.6 wheel channel is explicit for torch. Confirm the installed runtime and driver on the allocated card. Use [the PyTorch wheel table](https://pytorch.org/get-started/previous-versions/) and [uv locking documentation](https://docs.astral.sh/uv/concepts/projects/sync/). The currently installed uv might predate these options. Do not replace managed system software.

After review, use uv export with the frozen lock and approved extras to create a hashed dependency list, then prepare an approved local wheelhouse. Use `.venv/bin/python -m pip install --no-index --find-links private/wheels --require-hashes -r private/approved.txt` only after that list and wheelhouse have been independently checked. The launcher intentionally uses the existing `.venv/bin/python`. It never switches interpreters, deletes dependencies, resolves packages at runtime or sends data to an external model. Rerun tests and preserve version receipts. Never claim lock reproducibility from the untested optional groups.

Formatting, static typing and CI require their own tools. Suggested local review commands in a prepared environment are `ruff check cyberguard tests run.py`, `ruff format --check cyberguard` and `mypy cyberguard`. The included automated verification separately exercises syntax, contracts, negative controls and numerical invariants. Non-executed checks stay unverified.
