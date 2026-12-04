.PHONY: install test run-backend run-frontend mongo

install:
	uv pip install --python venv/bin/python -r requirements.txt pytest
	cd frontend && npm install

test:
	PYTHONPATH=$$PWD venv/bin/pytest -q tests

run-backend:
	PYTHONPATH=$$PWD venv/bin/uvicorn app:app --reload --port $${PORT:-8000}

run-frontend:
	cd frontend && npm run dev

# Local MongoDB via Docker (alternative: use an Atlas URI in .env)
mongo:
	docker run -d --name hybridrag-mongo -p 27017:27017 mongo:7
