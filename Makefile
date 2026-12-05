.PHONY: test phase1 phase2 phase3 phase4 phase5 tune-pid tune-mpc train-rl params
test:
	python -m pytest -q
params:
	python -m plant.params > docs/parameters.md
phase1:
	python scripts/phase1_step_responses.py
phase2:
	python scripts/phase2_baselines.py
tune-pid:
	python scripts/phase3_tune.py v1
	python scripts/phase3_tune.py v2
phase3:
	python scripts/phase3_report.py
tune-mpc:
	python scripts/phase4_tune.py
phase4:
	python scripts/phase4_report.py
train-rl:
	python scripts/phase5_train.py
phase5:
	python scripts/phase5_report.py
