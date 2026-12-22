FROM python:3.13-slim-bookworm
ENV PYTHONUNBUFFERED=1 TESSDATA_PREFIX=/usr/share/tesseract-ocr/5/tessdata
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 tesseract-ocr-eng && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir torch -c constraints.txt --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt -c constraints.txt
COPY app.py config.py ./
COPY src ./src
COPY .streamlit/config.toml .streamlit/config.toml
RUN useradd -m reader && mkdir -p storage data evaluation && chown -R reader:reader /app
USER reader
ENV RAG_AUTH=oidc
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 CMD ["python","-c","from urllib.request import urlopen; urlopen('http://127.0.0.1:8501/_stcore/health',timeout=3)"]
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.headless=true"]
