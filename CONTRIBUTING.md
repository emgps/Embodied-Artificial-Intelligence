# Contributing to embodiedkit

Thanks for helping out. This project is intentionally small and dependency-light;
please keep it that way.

## Development setup

```bash
git clone https://github.com/your-org/embodiedkit && cd embodiedkit
pip install -e ".[dev]"
pytest -q
python examples/quickstart.py
```

## Ground rules

- **`numpy` only** for the core. `hdf5` / `parquet` / `lerobot` / model adapters
  must stay behind optional extras and lazy imports.
- **Everything is a registry.** New policies / environments / formats plug in via
  `@POLICIES.register(...)` / `@ENVS.register(...)` / the `_WRITERS` / `_READERS`
  maps — no changes to the runners or CLI should be required.
- **Every format conversion round-trips.** Add a parametrised round-trip test in
  `tests/test_formats.py` when you add a format.
- **Keep the report contract.** New metrics should show up in `EvalResult` and be
  rendered by `report.render_markdown`.

## Pull requests

1. Open an issue first for anything beyond a small fix, so we can align on scope.
2. Add or update tests; CI must be green.
3. Update `README.md` if you add a user-facing feature or a new format.
4. One logical change per PR.

## Good first issues

- An RLDS / TFDS reader.
- An environment adapter for LIBERO / ManiSkill / SimplerEnv.
- A `leaderboard` CLI command that ranks several policies on one report.

## Code of conduct

Be kind and constructive. Assume good intent.
