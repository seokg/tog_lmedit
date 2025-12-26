
CKPT_PATH="./pretrained_models/pretrain/best.pth" # setting up dirs
VIDEO_DIR="./video" # directory containing the videos
SAVE_DIR="./output" 
python ./pipelines/emotion_manipulation.py \
--edit_scale 3 \
--video_dir $VIDEO_DIR \
--ckpt_path $CKPT_PATH \
--save_dir $SAVE_DIR