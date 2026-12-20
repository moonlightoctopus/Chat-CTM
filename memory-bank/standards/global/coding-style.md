# Coding Style

Observed conventions in this repo:
- Decorators: after adding a function above a decorated one, check which function the decorator now sits on (119ea8c moved `@torch.no_grad()` onto the wrong function).
- Flat layout of top-level Python scripts; modules import each other by name (`from ctm import CTM`). Keep that; do not introduce packages.
- Scripts are CLI tools using `argparse`; experiments are switched by flags (`--recall_mem`, `--core ca`), so new behaviour defaults OFF and old results stay reproducible.
- Versioned files for data generations (`chat_synth2..21.py`, `build_und2..4.py`): add a new file rather than edit a file that produced published results. `evalout/*_before_*.py` are frozen backups.
- Module docstring at the top states the idea and how it maps to the brain.
- `torch.manual_seed` for anything compared against a control.
- Use `#!/usr/bin/env bash` for shell scripts; the Mac is BSD/zsh (no GNU flags).
- Fix lint in files you touch. Ruff is configured in `pyproject.toml` (`make lint`) but red on existing code (41,746 findings); do not run `make format` on existing files until reformatting is decided. Follow PEP 8 and modern type hints in new code.
