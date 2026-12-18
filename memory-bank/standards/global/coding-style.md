# Coding Style

Observed conventions in this repo:
- Flat layout of top-level Python scripts; modules import each other by name (`from ctm import CTM`). Keep that; do not introduce packages.
- Scripts are CLI tools using `argparse`; experiments are switched by flags (`--recall_mem`, `--core ca`), so new behaviour defaults OFF and old results stay reproducible.
- Versioned files for data generations (`chat_synth2..21.py`, `build_und2..4.py`): add a new file rather than edit a file that produced published results. `evalout/*_before_*.py` are frozen backups.
- Module docstring at the top states the idea and how it maps to the brain.
- `torch.manual_seed` for anything compared against a control.
- Use `#!/usr/bin/env bash` for shell scripts; the Mac is BSD/zsh (no GNU flags).
- Fix lint in files you touch. No linter config exists yet; follow PEP 8 and modern type hints in new code.
