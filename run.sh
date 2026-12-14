#!/usr/bin/env bash

CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.run \
  --nproc_per_node=4 --master_port=4321 \
  basicsr/train.py \
  -opt options/train/GoPro/NAFNet-width32.yml --launcher pytorch