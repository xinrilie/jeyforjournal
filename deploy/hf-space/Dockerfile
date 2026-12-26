FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 https://github.com/xinrilie/jeyforjournal /repo

WORKDIR /repo/backend

RUN pip install --no-cache-dir -r requirements.txt

ENV USE_PREBUILT_INDEX=1 \
    DATA_DIR=/tmp/jejak-data \
    HF_HOME=/tmp/hf \
    PYTHONUNBUFFERED=1

RUN useradd -m -u 1000 user \
    && chown -R user:user /repo \
    && git config --system --add safe.directory /repo

USER user

EXPOSE 7860

CMD ["uvicorn", "jejak.main:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "7860"]
