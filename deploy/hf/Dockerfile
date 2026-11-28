FROM python:3.12-slim
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
RUN pip install --no-cache-dir fastapi==0.115.* "uvicorn[standard]==0.32.*" python-multipart numpy scipy opencv-python-headless imageio-ffmpeg pydantic
COPY --chown=user . .
USER user
ENV MM_PUBLIC=1 PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["python", "-m", "uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "7860"]
