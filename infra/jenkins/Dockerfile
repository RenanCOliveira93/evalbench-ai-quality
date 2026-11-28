# Local Jenkins controller for the demo pipeline (Compose profile "ci").
FROM docker.io/jenkins/jenkins:2.568.3-lts-jdk21
USER root
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/opt/uv-cache
# Container DNS on some desktop VMs (e.g. Podman machine) drops bursts of parallel lookups;
# fewer concurrent downloads plus extra retries keep `uv sync` reliable on such hosts.
ENV UV_CONCURRENT_DOWNLOADS=2 UV_HTTP_RETRIES=8
RUN uv python install 3.12 && mkdir -p /opt/uv-cache && chown -R jenkins:jenkins /opt/uv-python /opt/uv-cache
USER jenkins
# plugins.txt pins the full resolved set (direct plugins and their dependencies), so a rebuild
# installs exactly what was tested. To upgrade: bump versions, rebuild, run the pipeline.
COPY plugins.txt /usr/share/jenkins/ref/plugins.txt
RUN jenkins-plugin-cli --plugin-file /usr/share/jenkins/ref/plugins.txt
