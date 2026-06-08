# RA-SRI Project

This repository contains controlled robotic simulation experiments for the Robot-Adaptive Simulation Reliability Index (RA-SRI).

## Current Experiment

- Robot: 2-DOF manipulator
- Simulator: MuJoCo
- Task: circular end-effector trajectory tracking
- Perturbation: payload mass
- Metrics:
  - end-effector error
  - joint error
  - torque effort
  - energy proxy
  - RA-SRI

## Project Structure

```text
models/             MuJoCo robot models
configs/            RA-SRI weights and experiment settings
src/                Python experiment scripts
results/processed/  Processed experiment summaries
results/figures/    Generated figures
paper_outputs/      Tables and figures for paper writing