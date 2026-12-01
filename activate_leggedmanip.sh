#!/bin/bash

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate env_leggedmanip

# CUDA 动态库路径
export CUPTI_LIB="$HOME/software/isaac-sim-5.1.0/exts/omni.isaac.ml_archive/pip_prebundle/nvidia/cuda_cupti/lib"

export CUSPARSELT_LIB="$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cusparselt/lib"

export LD_LIBRARY_PATH="$CUPTI_LIB:$CUSPARSELT_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 国内镜像代理分流
export no_proxy="localhost,127.0.0.1,.tsinghua.edu.cn,.ustc.edu.cn,.nju.edu.cn${no_proxy:+,$no_proxy}"
export NO_PROXY="$no_proxy"

# pip 下载加速
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export PIP_DEFAULT_TIMEOUT=120
export PIP_RETRIES=5

echo "[INFO] LeggedManip environment activated."
