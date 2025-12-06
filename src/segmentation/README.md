# Road Frame Segmentation

This folder contains code for training a fast PyTorch segmentation model to identify roads, lanes, and cars on a simulated 3-lane highway.

## How to use

1. **Generate training dataset** using the simulation (see simulate_scene in train_segmentation.py)
    - Creates images and masks of simulated road scenes.
    - Customize `simulate_scene` to match your demo (proper lane/cars rendering output, etc).

2. **Train the model**
    - Run `train_segmentation.py` after creating data.
    - Improve `SimpleUNet` or use a pretrained backbone for accuracy if needed.
    - Outputs a saved model (for use in the demo pipeline).

3. **What to segment:**
    - Road boundaries
    - Lane markings
    - Other (red) cars as obstacles

All code is fast—should run on a laptop CPU in real time for small input sizes.
