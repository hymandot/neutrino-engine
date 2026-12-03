FROM python:3.13.5-slim-bookworm AS build
WORKDIR /workspace
COPY requirements/runtime.txt requirements/build.txt ./requirements/
RUN python -m venv /opt/neutrino && /opt/neutrino/bin/pip install --no-cache-dir -r requirements/runtime.txt -r requirements/build.txt
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN /opt/neutrino/bin/pip install --no-cache-dir --no-build-isolation --no-deps .

FROM python:3.13.5-slim-bookworm
COPY --from=build /opt/neutrino /opt/neutrino
ENV PATH="/opt/neutrino/bin:$PATH" OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
RUN groupadd --gid 10001 neutrino && useradd --uid 10001 --gid 10001 --no-create-home neutrino && mkdir /workspace && chown neutrino:neutrino /workspace
WORKDIR /workspace
USER neutrino
EXPOSE 8765
ENTRYPOINT ["neutrino"]
CMD ["--help"]
