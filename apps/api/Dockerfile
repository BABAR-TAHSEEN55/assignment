FROM python:3.13-slim


WORKDIR /app


RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*


COPY pyproject.toml uv.lock* ./


RUN pip install uv
RUN uv sync --no-dev


COPY . .


RUN mkdir -p services/pdfs


EXPOSE 8000


CMD ["uv", "run", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
