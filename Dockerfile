# One image, two uses: the read-only API (default) and the nightly job (deploy/nightly.sh).
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TZ=Asia/Kolkata \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1

WORKDIR /app

# Dependencies first, at the versions the test suite was run with, so code changes rebuild quickly.
COPY deploy/constraints.txt deploy/constraints.txt
RUN pip install --no-cache-dir -c deploy/constraints.txt numpy pandas scipy

COPY pyproject.toml README.md ./
COPY src src
RUN pip install --no-cache-dir -c deploy/constraints.txt .

COPY --chmod=755 deploy/nightly.sh /usr/local/bin/nightly.sh

# uid 1000 is the default login user on Ubuntu EC2 servers, so both sides can write to the data folder.
RUN useradd --uid 1000 --create-home app && mkdir /data && chown app /data
USER app

# Shown on the page. Last, so that a new version does not rebuild the layers above.
ARG VERSION=dev
ENV RISKENGINE_VERSION=$VERSION

EXPOSE 8766
CMD ["volengine", "risk-api", "--snapshot", "/data/risk/snapshot.json", "--host", "0.0.0.0", "--port", "8766"]
