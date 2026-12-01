FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py .
# data/, test/ and model.joblib are mounted at run time
CMD ["python", "train.py"]
