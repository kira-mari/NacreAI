# syntax=docker/dockerfile:1.7
# NacreAI : image commune (JupyterLab, application web, pipeline).
# - versions figées : installation depuis requirements.lock (build reproductible)
# - utilisateur non-root, même UID que l'hôte pour écrire dans outputs/ et notebooks/
# - aucune donnée du challenge copiée (voir .dockerignore)
FROM python:3.15-slim

ARG APP_UID=1000
ARG APP_GID=1000

LABEL org.opencontainers.image.title="nacreai" \
      org.opencontainers.image.description="NacreAI : identification de l'origine biologique de la nacre" \
      org.opencontainers.image.source="https://github.com/kira-mari/NacreAI"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Bibliothèques système minimales pour la lecture d'images
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Versions figées ; les roues PyTorch CPU viennent de l'index PyTorch (plus légères que CUDA)
COPY requirements.lock .
RUN pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cpu

# Utilisateur sans privilèges (réutilise le groupe s'il existe déjà, ex. sur un runner CI)
RUN (getent group "${APP_GID}" >/dev/null || groupadd --gid "${APP_GID}" nacreai) \
    && useradd --uid "${APP_UID}" --gid "${APP_GID}" --create-home --shell /usr/sbin/nologin nacreai \
    && mkdir -p /cache /app/outputs /app/notebooks \
    && chown -R "${APP_UID}:${APP_GID}" /cache /app

# Le code est monté en volume en développement ; copié pour le livrable final
COPY --chown=${APP_UID}:${APP_GID} src/ ./src/
COPY --chown=${APP_UID}:${APP_GID} app/ ./app/
# Classifieur micro livré (116 Ko) ; les poids DINOv2 se téléchargent au premier usage
COPY --chown=${APP_UID}:${APP_GID} models/ ./models/

USER nacreai
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
