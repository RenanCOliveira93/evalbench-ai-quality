# The official image ships without database and S3 drivers.
FROM ghcr.io/mlflow/mlflow:v3.18.0
RUN pip install --no-cache-dir psycopg2-binary==2.9.10 boto3==1.40.0
