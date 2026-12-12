# Course package provenance

## Reviewed dependency

- Release tag: `v1.0.1`
- Git commit: `240659d6032af66b639f95faedf2d658044f520c`
- Lockfile revision: `b2273932b739516263e4fe78fd6d3db54d0530cb` (`uv.lock`)

## Shared components used

I did not use any `rice_dsm` components

## Local extensions

I did not use any `rice_dsm` components

## Reproducibility statement

Create a clean environment and install the exact locked dependencies from the repository root:

```bash
uv sync --frozen
```

Verify the resolved package version and exact Git commit SHA:

```bash
uv run python -c "import importlib.metadata as m; d = m.distribution('my_package'); print('Version:', d.version); print('Direct URL:', d.read_text('direct_url.json'))"
```

The `direct_url.json` output confirms both the `requested_revision` (release tag) and the 40-character `commit_id` matching the reviewed dependency above.