FROM python:3.14

WORKDIR /app

COPY . .
RUN pip install -r requirements.txt

# Train model on build
RUN python train.py

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]