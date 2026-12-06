# iLotto dependency policy

## Environment

Use `uv` for the Python environment and dependency management. When the application is scaffolded, declare the supported Python range, runtime dependencies, development groups, and tool configuration in `pyproject.toml`. Generate and maintain `uv.lock` with `uv`. Use the locked environment for reproducible checks and experiments.

Python 3.12 and CPU-first PyTorch are the starting defaults for the LSTM CLI. Record the resolved PyTorch build, device, Python version, and other relevant runtime versions when an experiment depends on them. Evaluate accelerator support as a separate capability.

## Changes

- Prefer the standard library or an existing dependency when it meets the requirement. Add a package for a concrete task and document its maintenance, security, license, platform support, and runtime footprint.
- Place test, formatting, documentation, and packaging tools in appropriate development or optional groups. Review platform and supply-chain effects for native wheels and alternate package indexes.
- Use focused dependency updates. Review the lockfile diff, run applicable checks, and document changes that affect input handling, model results, or artifact compatibility.
- If standalone packaging is introduced, keep packaging tooling in the build environment and test the result on each supported target. Document the source and license of bundled models or datasets.

The Windows packaging group locks PyInstaller and its hooks for Python 3.12. The one-file build includes the CPU PyTorch runtime, locally built frontend, and dependency notices. The machine supplies WebView2, and the user supplies verified history. The [desktop guide](../docs/source/desktop.rst) contains the build command.

See [coding standards](AI_CODING_STANDARDS.md) for initial development tooling and [security](AI_SECURITY.md) for artifact and data handling.
