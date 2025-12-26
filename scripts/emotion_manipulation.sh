
CKPT_PATH="./pretrained_models/pretrain/best.pth" # setting up dirs
VIDEO_DIR="./video/m03.f8f8af8c.mp4" # directory containing the videos
SAVE_DIR="./output/wo_pti" 
python ./pipelines/emotion_manipulation.py \
--edit_scale 3 \
--video_dir $VIDEO_DIR \
--ckpt_path $CKPT_PATH \
--save_dir $SAVE_DIR \

VIDEO_DIR="./video/w09.4363755f.mp4"
SAVE_DIR="./output/wo_pti" 
python ./pipelines/emotion_manipulation.py \
--edit_scale 3 \
--video_dir $VIDEO_DIR \
--ckpt_path $CKPT_PATH \
--save_dir $SAVE_DIR \
