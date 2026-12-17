# GenModels_on_Manifolds

This repository contains the implementation and experiments for a project investigating the geometric properties of stochastic interpolants and the influence of interpolation paths on generative dynamics.

## Project Overview

The project investigates two main directions:

### 1. Intrinsic Dimension Estimation

We investigate score-based intrinsic dimension estimation using stochastic interpolants and singular value decomposition (SVD).

Experiments include:
- Synthetic manifolds with known intrinsic dimensions.
- Real-world image datasets.
- Score estimation using neural noise prediction.
- Singular value spectrum analysis.
- Intrinsic dimension estimation across interpolation times.

### 2. Interpolation Path Analysis

We investigate how different interpolation parameterizations affect velocity prediction.

We compare:
- Straight interpolation.
- Polynomial interpolation.

Evaluation includes:
- Training convergence.
- Validation velocity MSE.
- Smoothed validation MSE.
- Velocity discrepancy.
- Variance-related metrics.

## Datasets

### Synthetic
- Circle
- Sphere
- Torus
- Swiss roll
- Two moons
- Gaussian blobs
- Square mixtures

### Real-world
- MNIST
- FashionMNIST
- CIFAR-10
- CIFAR-100
- SVHN
- Flowers102
- AFHQ
