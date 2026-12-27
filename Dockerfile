# One image for the app, the recorder and the nightly job. See "Run it on a server" in README.md.
FROM ghcr.io/astral-sh/uv:0.9-python3.11-bookworm-slim AS packages
WORKDIR /src
COPY pyproject.toml uv.lock ./
# The locked PyTorch is the build for NVIDIA cards, several GB. Take the same version for processors.
RUN uv venv /venv \
 && uv export --quiet --locked --no-dev --no-emit-project --prune torch -o other.txt \
 && uv export --quiet --locked --no-dev --no-emit-project --no-hashes | sed -n 's/^\(torch==[0-9.]*\)+cu.*/\1+cpu/p' | head -1 > torch.txt \
 && test -s torch.txt \
 && VIRTUAL_ENV=/venv uv pip install --no-cache -r other.txt \
 && VIRTUAL_ENV=/venv uv pip install --no-cache -r torch.txt --index https://download.pytorch.org/whl/cpu

FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends tini && rm -rf /var/lib/apt/lists/* \
 && useradd --uid 1000 --create-home --home-dir /state/home nilm && chown -R nilm:nilm /state
COPY --from=packages /venv /venv
WORKDIR /app
COPY . .
ENV PATH=/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HOME=/state/home NILM_DATA=/state/data NILM_MODELS=/state/models NILM_HOUSE=/state/house.toml
USER 1000:1000
VOLUME /state
EXPOSE 8765
ENTRYPOINT ["tini", "--", "sh", "/app/deploy/start.sh"]
CMD ["app"]
