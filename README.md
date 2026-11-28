# ANN ODE Solver — Separation of Dissolved Substances — PyTorch

> **Reproduction of:** Kamal, Sulaiman & Alshammari (2022), Eur. Phys. J. Plus 137(9):1062
> **Original Paper:** https://doi.org/10.1140/epjp/s13360-022-03226-0

## Research Impact
- **Fluid Dynamics / Chemical Engineering:** Separation of dissolved substances from fluid flow.
- **Method:** Data-driven ANN can solve nonlinear ODEs where analytical solution is hard.
- **Transferable Skill:** Same workflow — generate data with numerical solver → train ANN → validate — is used in PINNs, digital twins, and scientific ML in Swedish R&D.

## What This Project Does
- ODE: d²u/dx² + (2x / sqrt(1 - α·u)) · du/dx = 0, u(0)=1, u(∞)=0, α = 0.9999
- Data Generation: RK4, 1001 points
- Model: ANN 1-25-1 in PyTorch
- 8 scenarios with different α values

## Results
- u'(0) = **-1.328127** (matches paper)
- Test MSE: **7.43e-05**
- Graphs: Solution comparison, Error histogram, Regression, Residuals — beautiful colorful paper-style plots

## Tech Stack
Python • PyTorch • NumPy • Matplotlib

## How to Run
```bash
pip install -r requirements.txt
python ode_ann.py
python Beautiful-Plots.py
```

## Author
**Mustafa Kamal** — First author of original EPJ Plus paper, MPhil Applied Mathematics
[GitHub](https://github.com/Mustafa-awkum) | [LinkedIn](https://www.linkedin.com/in/mustafa-kamal-8b5a7124a/) | mustafa113226@gmail.com
