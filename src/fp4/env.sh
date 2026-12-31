# The candidate runs in the runner's pinned vLLM image.
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export IK8=1 IK8F64=1 IKBN=128 IK8AEP=1 IK8PBM=32 IK8PBN=128 IK8RX2=1 IK8N1MAX=512
export TOKENIZERS_PARALLELISM=true
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}
