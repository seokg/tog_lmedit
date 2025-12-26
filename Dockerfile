# FROM nvcr.io/nvidia/pytorch:21.08-py3
# FROM tensorflow/tensorflow:1.14.0-gpu-py3
FROM seokg1023/audio2style:0.1
WORKDIR /workspace
RUN pip install -U pip
# RUN conda create -n lmedit python=3.7

# activate the conda environment as default
# RUN conda init
# RUN bash -c "source /opt/conda/etc/profile.d/conda.sh || source ~/anaconda3/etc/profile.d/conda.sh || source ~/miniconda3/etc/profile.d/conda.sh"

# entry point to workspace
ENTRYPOINT ["bash"]
