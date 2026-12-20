# Plotato Repository Guidelines

## Commit message style (required)

Every commit in `plotato` must follow this structure:

1. **Subject line**: Capitalized type + colon + short one-line summary:
   - `Feat: add native ternary projection`
   - `Fix: wrap long API signatures on mobile`
   - `Docs: add Read the Docs Astro build config`
   - `CI: run Rust visual baseline checks on push`
   - `Refactor: unify curved quiver RK4 integrator`
2. **Body**:
   - Start with `Closes #<number>` on the first body line if closing an issue.
   - Write a human-readable explanation of what changed and why.
   - Include a short code snippet showing usage or the key change when applicable.
   - Include an image link/path of visual changes when applicable (e.g. rendered plot or screenshot).

## Testing & checks

- Use `micromamba run -n ultraplot-dev` for Python commands and `pytest tests/python/`.
- Run `cargo test -p plotato --test visual_consistency` for Rust internal visual baseline checks.
- Run `python3 tools/gen_bindings.py --check` when modifying `schema/api_ops.json`.
- Run `cd website && pnpm check && pnpm build` for website changes.
