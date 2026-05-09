FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV FLAGS_use_mkldnn=0

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

EXPOSE 9888

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "9888"]
