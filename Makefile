.PHONY: paper-a setup dev backend frontend test lint e2e train-default eval-default docker clean

BACK := backend
PY := $(BACK)/.venv/bin/python

setup:
	@if command -v uv >/dev/null 2>&1; then \
		cd $(BACK) && uv venv -q --allow-existing --python 3.11 .venv && uv pip install -q --python .venv/bin/python -e ".[dev]"; \
	else \
		cd $(BACK) && python3.11 -m venv .venv && .venv/bin/pip install -q -U pip && .venv/bin/pip install -q -e ".[dev]"; \
	fi
	cd frontend && npm ci --no-audit --no-fund
	cd frontend && npx playwright install chromium

# backend on :8000 + Vite on :5173 (opens the browser); Ctrl-C stops both
dev:
	@trap 'kill 0' INT TERM EXIT; \
	(cd $(BACK) && .venv/bin/uvicorn api.main:app --port 8000) & \
	(cd frontend && npx vite --port 5173 --strictPort --open) & \
	wait

backend:
	cd $(BACK) && .venv/bin/uvicorn api.main:app --port 8000 --reload

frontend:
	cd frontend && npx vite --port 5173

test:
	cd $(BACK) && .venv/bin/pytest -q
	cd frontend && npm test --silent

lint:
	cd $(BACK) && .venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/mypy marl_mtsp api
	cd frontend && npm run lint && npm run typecheck

e2e:
	cd frontend && npm run e2e

# Reproduce all shipped models, ablation runs and eval reports (~9 min on a 14-core M3 Max)
train-default:
	cd $(BACK) && .venv/bin/python -m marl_mtsp.ship --workers 6

paper-a:  ## Paper A: 14 ablation arms x 5 seeds, eval, report (~30-40 min)
	cd backend && .venv/bin/python -m marl_mtsp.paper_a --workers 6

eval-default:
	cd $(BACK) && .venv/bin/python -m marl_mtsp.ship --stage eval

docker:
	docker compose up --build

clean:
	rm -rf data frontend/dist
