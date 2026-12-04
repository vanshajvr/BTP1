.PHONY: test phase1 phase2 params
test:
	python -m pytest -q
params:
	python -m plant.params > docs/parameters.md
phase1:
	python scripts/phase1_step_responses.py
phase2:
	python scripts/phase2_baselines.py
