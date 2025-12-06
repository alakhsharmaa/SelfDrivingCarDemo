# Self-Driving Car End-to-End Demo

This project demonstrates an end-to-end self-driving car pipeline, including:
- A real-time 3-lane road simulation (blue agent, red cars, proper lane/road boundaries)
- Road scene segmentation using a custom PyTorch CNN
- A Q-learning agent that selects steering actions (discrete angles)
- Integration of both models for live demo with multiple visual outputs

## Directory Structure
- `src/segmentation`  — Train and use segmentation model (road, lanes, cars)
- `src/rl_decision`   — Q-learning or DQN agent for steering decisions from states
- `src/pipeline`      — Demo runner: sim, segmentation, RL decision, live display
- `data/`             — Optionally, generated training/validation frames for segmentation

## Workflow
1. **Run or generate training data** using the simulation for segmentation labels.
2. **Train the PyTorch segmentation model** (`src/segmentation`).
3. **Train the RL agent** (`src/rl_decision`).
4. **Run the full demo pipeline** (`src/pipeline`), which visually shows:
    - Simulated road/cars
    - Segmentation mask overlay
    - RL agent's action (steering left/right/straight, discretized in degrees)

### Requirements
- Python 3.9+
- PyTorch 2.x
- pygame, numpy, matplotlib (for visuals and training)

See each directory for further details and step-by-step instructions. Designed for real-time demo on commodity hardware (MacBook, etc).
