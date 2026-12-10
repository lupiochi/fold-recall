# The service of this repository in a container. CPU only; the image holds no key and no model.
#
#   docker build -t fold-recall .
#   docker run --rm -p 127.0.0.1:8000:8000 fold-recall      # the replayed demo of demo/DEMO.md
#
# compose.yaml adds a second way to run it: the same service with an open-weight model behind /judge.
#
# Python 3.14 and requirements-lock.txt are the package set the test suite was run with (see the lock file).
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so a change to the code does not reinstall them.
COPY requirements-lock.txt ./
RUN pip install -r requirements-lock.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

# The demo: two recorded episodes and the small tool table (198 sequences). The study's own tool table and the
# stability data are not in the image.
COPY demo ./demo

RUN useradd --create-home --uid 10001 app
USER app

ENV HOST=0.0.0.0 \
    PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=5 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['PORT'] + '/health', timeout=2)"]

CMD ["python", "demo/serve_demo.py"]
