# Emotion Manipulation for Talking-Head Videos via Facial Landmarks
Official implementation of Emotion Manipulation for Talking-head Videos via Facial Landmarks

[project page](https://lmedit.github.io) / [paper](https://www.dropbox.com/scl/fi/intvmwrhcdd4aowaw14ti/preprint_LMEDIT.pdf?rlkey=7zflk567k2d8tgua1kz6vpipx&e=1&dl=0)


# TODO
- [x] initial commit
- [ ] upload latent editing direction
- [ ] upload image manipulation and video reenactment pipeline

# Installation

1. Clone the repository 
```bash
git clone https://github.com/seokg/tog_lmedit.git
```

2. Download the checkpoints
```bash
# ConvMLP weights
mkdir pretrained_models
wget https://www.dropbox.com/s/vl6je60wxjdrkx5/lm_edit_ckpt.tar?dl=0 -O ./pretrained_models/lm_edit_ckpt.tar
cd pretrained_models && tar -xvf lm_edit_ckpt.tar
rm -f lm_edit_ckpt.tar
cd ..

# MLP_lm weights
wget https://www.dropbox.com/s/uwfndcj4apfxkhh/latent2lmsv2.pth?dl=0 -O ./pretrained_models/latent2lmsv2.pth
cp ./pretrained_models/latent2lmsv2.pth core/latent2lmsv2.pth

# ETC weights 
wget https://www.dropbox.com/s/vqcnz0guu3nwlmh/pretrain_weights.tar?dl=0 -O ./pretrained_models/pretrain_weights.tar
cd pretrained_models && tar -xvf pretrain_weights.tar
cd ..
```

3. Environmenet setup
* Use the following docker image
```
seokg1023/audio2style:0.1
```
* Build the docker container service using docker-compose
```bash
docker-compose up -d tog_lmedit
```

* Attach to the container
```bash
docker exec -it tog_lmedit /bin/bash 
```

* Install python packages
```bash
bash script/install.sh
```

# Inference 
* Run emotion manipulation
```bash
CKPT_PATH="./pretrained_models/pretrain/best.pth" # setting up dirs
VIDEO_DIR="./video/m03.mp4" # directory containing the videos
SAVE_DIR="./output" 
python ./pipelines/emotion_manipulation.py \
--edit_scale 3 \
--video_dir $VIDEO_DIR \
--ckpt_path $CKPT_PATH \
--save_dir $SAVE_DIR
```


# Troubleshooting
* Facing CUDA Error? - copy cpp_extention.py to the torch package directory
```bash
# find the directory that has bin
export CUDA_HOME=/usr/local/cuda-12.1
export PATH="/usr/local/cuda-12.1/bin/:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH"



export CUDA_HOME=/usr/local/cuda
export PATH="/usr/local/cuda/bin/:$PATH"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:$LD_LIBRARY_PATH"


cp cpp_extension.py /usr/local/lib/python3.8/dist-packages/torch/utils/cpp_extension.py
```


# Reference 
The following project uses codes and weights from the following projects
* [e4e](https://github.com/omertov/encoder4editing)
* [HRNet](https://github.com/HRNet/HRNet-Facial-Landmark-Detection)
* [LPIPS](https://github.com/richzhang/PerceptualSimilarity)
* [Arcface](https://github.com/ronghuaiyang/arcface-pytorch)
```
@article{tov2021designing,
  title={Designing an Encoder for StyleGAN Image Manipulation},
  author={Tov, Omer and Alaluf, Yuval and Nitzan, Yotam and Patashnik, Or and Cohen-Or, Daniel},
  journal={arXiv preprint arXiv:2102.02766},
  year={2021}
}
@inproceedings{SunXLW19,
  title={Deep High-Resolution Representation Learning for Human Pose Estimation},
  author={Ke Sun and Bin Xiao and Dong Liu and Jingdong Wang},
  booktitle={CVPR},
  year={2019}
}
@article{WangSCJDZLMTWLX19,
  title={Deep High-Resolution Representation Learning for Visual Recognition},
  author={Jingdong Wang and Ke Sun and Tianheng Cheng and Borui Jiang and Chaorui Deng and Yang Zhao and Dong Liu and Yadong Mu and Mingkui Tan and Xinggang Wang and Wenyu Liu and Bin Xiao},
  journal={TPAMI}
  year={2019}
}
@inproceedings{zhang2018perceptual,
  title={The Unreasonable Effectiveness of Deep Features as a Perceptual Metric},
  author={Zhang, Richard and Isola, Phillip and Efros, Alexei A and Shechtman, Eli and Wang, Oliver},
  booktitle={CVPR},
  year={2018}
}
```

# Citation
If you find our work useful, please cite the following paper:

```
@article{seo2025emotion,
  title={Emotion Manipulation for Talking-Head Videos via Facial Landmarks},
  author={Seo, Kwanggyoon and Culaway, Rene and Lee, Byeong-Uk and Noh, Junyong},
  journal={ACM Transactions on Graphics},
  volume={45},
  number={1},
  pages={1--15},
  year={2025},
  publisher={ACM New York, NY}
}
```

