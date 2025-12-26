
# ConvMLP weights
mkdir pretrained_models
wget https://www.dropbox.com/s/vl6je60wxjdrkx5/lm_edit_ckpt.tar?dl=0 -O ./pretrained_models/lm_edit_ckpt.tar
cd pretrained_models && tar -xvf lm_edit_ckpt.tar
rm -f lm_edit_ckpt.tar
cd ..

# MLP_lm weights
wget https://www.dropbox.com/s/uwfndcj4apfxkhh/latent2lmsv2.pth?dl=0 -O ./pretrained_models/latent2lmsv2.pth
cp ./pretrained_models/latent2lmsv2.pth core/latent2lmsv2.pth

# editing dirs
wget https://www.dropbox.com/scl/fi/47wdfvz8rmsfyi38az221/edits.pth?rlkey=xfof55216b8vfmawvyf3z9lua&st=prqz7qij&dl=0 -O ./pretrained_models/edits.pth

# ETC weights 
wget https://www.dropbox.com/s/vqcnz0guu3nwlmh/pretrain_weights.tar?dl=0 -O ./pretrained_models/pretrain_weights.tar
cd pretrained_models && tar -xvf pretrain_weights.tar
cd ..

