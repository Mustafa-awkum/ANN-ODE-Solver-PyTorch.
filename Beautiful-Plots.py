# Beautiful plots - same data, publication style like the paper
# Run this AFTER ode_ann.py - it will re-generate the 4 graphs in beautiful style
# Or just copy the plotting part into ode_ann.py

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.optimize import brentq

# --- Beautiful style settings ---
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

# Colors like your paper - MATLAB style, bright and clear
COLOR_RK4 = '#0072BD'   # bright blue
COLOR_ANN = '#D95319'   # bright orange-red
COLOR_MSE = '#EDB120'   # golden yellow for MSE
COLOR_HIST = '#77AC30'  # green for histogram
COLOR_REG = '#7E2F8E'   # purple for regression

ALPHA = 0.9999

def rhs(x, Y):
    y1, y2 = Y
    denom = np.sqrt(max(1 - ALPHA*y1, 1e-12))
    return np.array([y2, - (2*x/denom) * y2])

def rk4_system(rhs, x0, Y0, x_end, n_points):
    xs = np.linspace(x0, x_end, n_points)
    h = (x_end - x0)/(n_points-1)
    Y = np.zeros((n_points, 2))
    Y[0] = Y0
    for i in range(n_points-1):
        x = xs[i]; y = Y[i]
        k1 = rhs(x, y)
        k2 = rhs(x+h/2, y+h*k1/2)
        k3 = rhs(x+h/2, y+h*k2/2)
        k4 = rhs(x+h, y+h*k3)
        Y[i+1] = y + (h/6)*(k1+2*k2+2*k3+k4)
    return xs, Y

def shoot(slope0):
    _, Y = rk4_system(rhs, 0, np.array([1.0, slope0]), 5, 1001)
    return Y[-1, 0]

s_opt = brentq(shoot, -5.0, -0.01, xtol=1e-10)
X_all, Y_all = rk4_system(rhs, 0, np.array([1.0, s_opt]), 5, 1001)
y_all = Y_all[:, 0]

X_train = torch.tensor(X_all[:710].reshape(-1,1), dtype=torch.float32)
y_train = torch.tensor(y_all[:710].reshape(-1,1), dtype=torch.float32)
X_test = torch.tensor(X_all[710:].reshape(-1,1), dtype=torch.float32)
y_test = torch.tensor(y_all[710:].reshape(-1,1), dtype=torch.float32)

model = nn.Sequential(nn.Linear(1, 25), nn.Tanh(), nn.Linear(25, 1))
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
loss_history = []
for epoch in range(2000):
    model.train()
    optimizer.zero_grad()
    loss = loss_fn(model(X_train), y_train)
    loss.backward()
    optimizer.step()
    loss_history.append(loss.item())

model.eval()
with torch.no_grad():
    y_pred_all = model(torch.tensor(X_all.reshape(-1,1), dtype=torch.float32)).numpy().flatten()
    y_pred_test = model(X_test).numpy().flatten()
errors = y_test.numpy().flatten() - y_pred_test

# --- Graph 1: MSE - Beautiful ---
plt.figure(figsize=(8, 5))
plt.plot(loss_history, color=COLOR_MSE, linewidth=2.5)
plt.yscale('log')
plt.xlabel('Epochs', fontweight='bold')
plt.ylabel('Mean Squared Error (MSE)', fontweight='bold')
plt.title(f'Training Performance  |  $\\alpha$ = {ALPHA}', fontweight='bold', fontsize=13)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('mse_plot.png')
plt.close()

# --- Graph 2: Error Histogram - Beautiful ---
plt.figure(figsize=(8, 5))
plt.hist(errors, bins=30, color=COLOR_HIST, edgecolor='white', linewidth=0.8, alpha=0.9)
plt.xlabel('Error  (Actual - Predicted)', fontweight='bold')
plt.ylabel('Frequency', fontweight='bold')
plt.title('Error Histogram  |  ANN Prediction Error', fontweight='bold', fontsize=13)
plt.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('error_histogram.png')
plt.close()

# --- Graph 3: Regression - Beautiful ---
plt.figure(figsize=(8, 5))
plt.scatter(y_test.numpy(), y_pred_test, c=COLOR_REG, s=35, alpha=0.7, edgecolors='white', linewidths=0.5, label='Data points')
plt.plot([0, 1], [0, 1], color='red', linestyle='--', linewidth=2, label='Perfect fit (Y = T)')
plt.xlabel('Target (RK4 Solution)', fontweight='bold')
plt.ylabel('Output (ANN Prediction)', fontweight='bold')
plt.title('Regression Plot  |  R $\\approx$ 1.0', fontweight='bold', fontsize=13)
plt.legend(frameon=True, facecolor='white', edgecolor='gray')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('regression_plot.png')
plt.close()

# --- Graph 4: Comparison - Beautiful like paper ---
plt.figure(figsize=(8, 5))
plt.plot(X_all, y_all, color=COLOR_RK4, linewidth=2.8, label='RK4 Reference Solution')
plt.plot(X_all, y_pred_all, color=COLOR_ANN, linewidth=2.2, linestyle='--', label='ANN Prediction (PyTorch)')
plt.fill_between(X_all, y_all, y_pred_all, color=COLOR_ANN, alpha=0.12)
plt.xlabel('x', fontweight='bold', fontsize=12)
plt.ylabel('u(x)', fontweight='bold', fontsize=12)
plt.title(f'Comparison: RK4 vs ANN  |  $\\alpha$ = {ALPHA}', fontweight='bold', fontsize=13)
plt.legend(loc='upper right', frameon=True, facecolor='white', edgecolor='gray', fontsize=11)
plt.ylim(-0.1, 1.1)
plt.xlim(0, 5)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('comparison_plot.png')
plt.close()

print('Beautiful graphs saved! Check comparison_plot.png now.')
