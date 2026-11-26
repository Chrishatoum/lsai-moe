export SQ=/iopsstor/scratch/cscs/$USER
export PYTORCH_IMG=nvcr.io#nvidia/pytorch:25.06-py3
export VLLM_IMG=nvcr.io#nvidia/vllm:26.08-py3
export MEGATRON=$SQ/Megatron-LM
export MEGATRON_REF=core_v0.14.0
export HF_HOME=$SQ/hf
# keep host conda/miniforge out of the container: --export=ALL would put its python first
export PATH=$(tr : '\n' <<< "$PATH" | grep -vE 'conda|miniforge|mamba' | paste -sd: -)
unset PYTHONHOME CONDA_PREFIX CONDA_DEFAULT_ENV
