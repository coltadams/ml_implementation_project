# Course package provenance

## Reviewed dependency

- Release tag: `v1.0.3`
- Git commit: `2911c9c14c0b4174f5451c16ac1d8fee226f3eb8`
- Lockfile revision: `0e481f42ca1b21aae8f49069a2d178c11448be9e` (`uv.lock`)

## Shared components used

I did not use any `rice_dsm` components

## Local extensions

I did not use any `rice_dsm` components

## Reproducibility statement

To recreate the exact locked environment from a clean checkout of this repository, run:

```bash
uv sync --frozen
```

To verify the resolved package version and exact Git commit SHA in the installed environment, run:

```bash
uv run python -c "import importlib.metadata as m; [print(d.metadata['Name'], d.version, d.read_text('direct_url.json')) for d in m.distributions() if d.read_text('direct_url.json')]"
```

The `direct_url.json` output confirms the pinned release tag (`requested_revision`) and the 40-character commit SHA (`commit_id`) matching the reviewed dependency recorded above.

To verify that all tests pass in the synced environment, run:

```bash
uv run pytest -v
```