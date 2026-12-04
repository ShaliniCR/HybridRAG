import uvicorn

from src.backend import create_app
from src.backend.config import config

app = create_app()

if __name__ == "__main__":
    uvicorn.run("app:app", host=config.HOST, port=config.PORT)
