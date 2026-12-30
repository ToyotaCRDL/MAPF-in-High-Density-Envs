# PHANS (MAPF-HD, IEEE RAM 2026): CPU-only replication image, versions of environment.yml.
#   docker build -t phans .
#   docker run --rm --init --network none phans
# Keep the figure and GIF: add  -v "$PWD/out:/out"  (writable by uid 1001)
# The licence (LICENCE.md) allows non-commercial research use and grants no right to
# distribute: build the image locally, do not publish it.
FROM python:3.11-slim-trixie
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "numpy==2.3.*" "matplotlib==3.9.*" "pillow==10.*"
RUN useradd -m -u 1001 demo && mkdir /out && chown demo /out
WORKDIR /app
COPY . /app
RUN chown demo /app
ENV MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app:/app/docker OUT_DIR=/out
USER demo
CMD ["python", "docker/demo.py"]
