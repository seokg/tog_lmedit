#!/bin/bash
pip install -U pip
pip install -U setuptools wheel
pip install -r requirements.txt
apt-get update
apt install -y cmake  build-essential
apt-get install -y libgl1
pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless
pip install opencv-contrib-python==4.5.5.62
