
# ==================================================
# RetailFlow Custom Airflow Image
# ==================================================

FROM apache/airflow:3.4.1


# 1. Install operating system dependencies
USER root

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    openjdk-21-jre-headless \
    procps \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*


# 2. Configure Java for PySpark
ENV JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64


# 3. Return to the standard Airflow user
USER airflow


# 4. Copy dependency specifications
COPY requirements-data.txt /opt/airflow/requirements-data.txt

COPY requirements-dbt.txt /opt/airflow/requirements-dbt.txt


# 5. Create the Data Engineering and ML environment
RUN python -m venv /opt/airflow/venv-data \
    && /opt/airflow/venv-data/bin/python -m pip install \
    --no-cache-dir \
    -r /opt/airflow/requirements-data.txt \
    && /opt/airflow/venv-data/bin/python -m pip check


# 6. Install compilation tools for dbt dependencies
USER root

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    build-essential \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

USER airflow


# 7. Verify compiler and Python headers
RUN gcc --version \
    && python -c "import sysconfig; from pathlib import Path; p = Path(sysconfig.get_path('include')) / 'Python.h'; print('Python header:', p); assert p.is_file(), 'Python development headers missing'"


# 8. Create the isolated dbt environment
RUN python -m venv /opt/airflow/venv-dbt \
    && /opt/airflow/venv-dbt/bin/python -m pip install \
    --no-cache-dir \
    -r /opt/airflow/requirements-dbt.txt \
    && /opt/airflow/venv-dbt/bin/python -m pip check


# 9. Verify critical dependencies during the build
RUN java -version \
    && airflow version \
    && /opt/airflow/venv-data/bin/python -c \
    "import pyspark, pandas, numpy, pyarrow, boto3, sklearn, scipy, joblib; print('RetailFlow data dependencies verified')" \
    && /opt/airflow/venv-dbt/bin/python -c \
    "import mmh3; print('mmh3 verified')" \
    && /opt/airflow/venv-dbt/bin/dbt --version
