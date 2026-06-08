# Unitree Go2 Reinforcement Learning in Isaac Sim

## Overview
This repository contains the environment configurations and reward engineering logic used to train a robust locomotion policy for the Unitree Go2 quadruped robot. The training was conducted using NVIDIA Isaac Sim, IsaacLab, and the RSL_RL library (PPO algorithm).

## The Challenge: Reward Hacking
During initial training, the policy discovered local optima, resulting in unnatural gaits such as:
* Walking backwards to protect front-facing sensors.
* High-swinging "flailing" of the front legs to clear rough terrain blocks.

## Reward Engineering & Solutions
To enforce a natural, forward-facing, energy-efficient trot, the environment was strictly constrained. Key adjustments in `rough_env_cfg.py` include:
* **Directional Forcing:** Constrained the base velocity commands to strictly positive values.
* **Posture Penalties:** Heavily penalized Z-axis linear velocity and XY-axis angular velocity to force the torso to remain flat while the legs absorb shock.
* **Action Rate Smoothing:** Applied an L2 regularization penalty to the joint accelerations to prevent high-frequency, jerky motor commands.

## Results
The policy was trained from scratch for 3,000 iterations.
![Training Progress](training_progress_forward.png)

*(See attached video for the final gait visualization)*
### Locomotion Milestone (Model 5650)


https://github.com/user-attachments/assets/4162aca7-bbd6-40a5-9afa-17f722e030cb

