# SSL-JigsawPuzzles
# Self-Supervised Learning: Jigsaw Puzzles on CIFAR-10

This repository contains a PyTorch implementation of a Self-Supervised Learning (SSL) pipeline using the **Jigsaw Puzzle pretext task** on the CIFAR-10 dataset. 

The project demonstrates how a neural network can learn meaningful visual representations without manual labels by solving image-based puzzles, which are then evaluated using a standard linear probing protocol.

## Project Overview

The pipeline is split into two main phases:

1. **Pretraining (Pretext Task)**: 
   - Images from the CIFAR-10 dataset are split into a 2x2 grid (4 patches).
   - These patches are shuffled using a predefined set of 24 permutations (4!).
   - A custom `ResNet-18` encoder processes each patch, and a Multi-Layer Perceptron (MLP) head predicts which permutation was applied.
   - The encoder learns spatial and contextual features of the images to solve this task.

2. **Linear Evaluation (Downstream Task)**:
   - The pretrained `ResNet-18` encoder's weights are frozen.
   - A single linear classification layer is attached to the encoder.
   - The linear classifier is trained on the original CIFAR-10 training set (10 classes) to evaluate the quality of the learned representations.

## Results

After 30 epochs of pretraining on the jigsaw task, the linear evaluation protocol achieves a final accuracy of **~55.58%** on the CIFAR-10 test set. This demonstrates that the model successfully learned useful feature representations purely from spatial reasoning.

## Dependencies

To run this notebook, you will need the following libraries:
* `torch`
* `torchvision`
* `numpy`
* `matplotlib`

You can install them via pip:
```bash
pip install torch torchvision numpy matplotlib
