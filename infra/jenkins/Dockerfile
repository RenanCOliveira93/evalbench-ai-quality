# Local Jenkins controller for the demo pipeline (Compose profile "ci").
FROM docker.io/jenkins/jenkins:2.479.2-lts-jdk21
USER root
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/opt/uv-cache
RUN uv python install 3.12 && mkdir -p /opt/uv-cache && chown -R jenkins:jenkins /opt/uv-python /opt/uv-cache
USER jenkins
RUN jenkins-plugin-cli --plugins \
      configuration-as-code job-dsl workflow-aggregator git htmlpublisher junit timestamper
