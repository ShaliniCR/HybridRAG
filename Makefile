.PHONY: install test smoke run-backend run-frontend mongo

install:
	uv pip install --python venv/bin/python -r requirements-dev.txt
	cd frontend && npm install

# Offline tests: in-memory MongoDB, fake embeddings, no API keys needed.
test:
	venv/bin/pytest -q

# Live end-to-end check against a running app: make smoke URL=https://your-app.onrender.com
smoke:
	venv/bin/python scripts/smoke_test.py $${URL:-http://localhost:8000}

run-backend:
	PYTHONPATH=$$PWD venv/bin/uvicorn app:app --reload --port $${PORT:-8000}

run-frontend:
	cd frontend && npm run dev

# Local MongoDB via Docker (alternative: use an Atlas URI in .env)
mongo:
	docker run -d --name hybridrag-mongo -p 27017:27017 mongo:7
