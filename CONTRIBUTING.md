# Contributing to TaintFish

```bash
python -m venv .venv
.venv/Scripts/activate
pip install -e ".[dev]"
ruff format --check src tests examples
ruff check src tests examples
mypy src tests
pytest -v
python scripts/check_clean_room.py
```
