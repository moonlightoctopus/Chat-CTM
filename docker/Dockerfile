# ChatCTM training, as it ran on the GPU laptop.   Build:  docker build -t chatctm-train docker
# The default torch from PyPI for Linux includes CUDA (a recent one: new GPUs work, the graphics driver must be recent too).
# If the driver is older (and the GPU is not a very new one), build with the CUDA 12.6 build the laptop used:
#   docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu126 -t chatctm-train docker
FROM python:3.12-slim
ARG TORCH_VERSION=2.14.1
ARG TORCH_INDEX=https://pypi.org/simple
ENV PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility OMP_WAIT_POLICY=PASSIVE
RUN pip install --no-cache-dir --index-url ${TORCH_INDEX} torch==${TORCH_VERSION} && pip install --no-cache-dir numpy

# code and data (large, changes rarely), then the starting models and jobs
COPY app/run /app/run
RUN mkdir -p /app/seed && mv /app/run/out /app/seed/out && ln -s /ctm/out /app/run/out
COPY app/queue /app/seed/queue
COPY runner.py /app/runner.py

WORKDIR /app/run
VOLUME ["/ctm"]
CMD ["python", "/app/runner.py"]
