FROM python:3.8.12-slim

WORKDIR /app

COPY ["deployment_dependencies.txt", "./"]

RUN pip install --no-cache-dir -r deployment_dependencies.txt

COPY ["predict.py", "model.bin", "./"]

EXPOSE 9696

ENTRYPOINT ["gunicorn", "--bind=0.0.0.0:9696", "predict:app"]