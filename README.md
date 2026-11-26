# ANN Solution of Thesis ODE using PyTorch

Reproduction of Kamal et al. (2022), Eur. Phys. J. Plus - Quantitative features analysis of a model for separation of dissolved substances from a fluid flow using a hybrid heuristic.

**ODE:** d2u/dx2 + (2x / sqrt(1 - alpha*u)) * du/dx = 0, u(0)=1, u(inf)=0

**Method:** Shooting Method + RK4 to generate 1001 points on [0,5], then train MLP (1-25-1) in PyTorch. Previously done in Mathematica + MATLAB nntool (LMB-NN), now reproduced in Python / PyTorch.

**Main file:** Beautiful-Plots.py

**Scenarios:** alpha = 0.9999, 0.19, 0.4375, 0.75, 0.5556, 0.84, 0.9506, 0.6914

## How to run
```
pip install -r requirements.txt
python Beautiful-Plots.py
```

## Results

### Comparison: RK4 vs ANN
[Comparison](comparison_plot.png)

### Training MSE
[MSE](mse_plot.png)

### Error Histogram
[Error](error_histogram.png)

### Regression
[Regression](regression_plot.png)
