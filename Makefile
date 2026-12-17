.PHONY: test verify

# The CPU test suite (no GPU, no data, no network).
test:
	uv run python tests/run_tests.py

# Numerical checks of the results proved in formal/ (NumPy only).
verify:
	uv run python -m scripts.verify_focus_theory
