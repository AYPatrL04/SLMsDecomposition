# Base image for every run (the "base" image of a run spec).
# Built for GPUs whose NVIDIA driver supports CUDA 11.8 or newer (the A6000 server's driver, 525 / CUDA 12.0, cannot run
# CUDA 12.6 builds of PyTorch), so this uses the newest PyTorch with a CUDA 11.8 build. Exact packages: requirements-base.txt.
#   docker build -t slm-decomposition:torch2.7.1-tf5.22.2 -f pipeline/environment/Dockerfile .
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
RUN pip install transformers==5.22.2 accelerate==1.15.0 PyYAML==6.0.3 numpy==2.5.4 safetensors==0.8.0
