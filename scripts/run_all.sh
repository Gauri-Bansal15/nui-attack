#!/usr/bin/env bash
# Full experiment grid: 4 models x 3 datasets (train -> evaluate -> t-SNE for MobileNetV3).
set -e
for ds in cifar10 caltech256 tinyimagenet; do
  for m in vgg resnet mobilenetv3 inceptionv3; do
    python -m nui.train    --dataset $ds --model $m --epochs 5
    python -m nui.evaluate --dataset $ds --model $m
  done
  python -m nui.tsne --dataset $ds --model mobilenetv3 --mask 1
done
