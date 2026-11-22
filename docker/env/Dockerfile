FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    CACTUS_TELEMETRY=0 HF_HUB_DISABLE_TELEMETRY=1 \
    MINIWOB_URL=file:///opt/miniwob-plusplus/miniwob/html/miniwob/

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# MiniWoB++ task pages (static HTML), pinned to the commit BrowserGym expects
RUN git clone --filter=blob:none https://github.com/Farama-Foundation/miniwob-plusplus.git /opt/miniwob-plusplus \
    && git -C /opt/miniwob-plusplus checkout -q 7fd85d71a4b60325c6585396ec4f48377d049838 \
    && rm -rf /opt/miniwob-plusplus/.git

RUN pip install --no-cache-dir browsergym-miniwob==0.14.3 cactus-compute==4.2.3 \
    && playwright install --with-deps chromium \
    && rm -rf /var/lib/apt/lists/*

# Bake Mirage engine + weights (~25 MB) so runs work offline
RUN python -c "import cactus; cactus.Mirage()"

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e .
