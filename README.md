# Heat Sink Optimization with a Parametric PINN

This repository contains a Jupyter notebook for exploring heat-sink fin geometry and material selection: [`heatsink.ipynb`](heatsink.ipynb).

## What it does

The notebook uses a two-stage workflow:

1. **Fin geometry optimization:** sweeps fin length, thickness, and spacing, selecting the geometry with the highest analytically estimated effective convection coefficient for a copper sink.
2. **Material screening:** trains a physics-informed neural network (PINN) to estimate temperatures across a layered chip/package/heat-sink stack as sink thermal conductivity varies, then ranks candidate materials by predicted peak chip temperature.

It also compares a nominal copper case against an approximately 50 °C Flotherm reference and plots temperature fields, training loss, material ranking, and a cross-section. The reference is a calibration target, not a guarantee of agreement with a separate thermal simulation.

## Requirements

- Python 3.12 (the notebook kernel metadata specifies Python 3.12)
- Jupyter Notebook or JupyterLab
- PyTorch
- NumPy
- Matplotlib

Install the Python packages in your environment, then launch Jupyter, open `heatsink.ipynb`, and run the cells in order. A CUDA-enabled PyTorch installation can use a compatible GPU; otherwise the notebook selects the CPU automatically. Stage B trains for up to 3,000 steps and may take a while, especially on CPU.

## Generated files

Running the notebook can create:

- `stage2_validation.png` — PINN validation plots
- `stage2_ranking.png` — candidate material ranking
- `stage2_crosssection.png` — temperature cross-section visualization
- `stage2_material_checkpoint.pt` — Stage B training checkpoint

**Checkpoint warning:** a notebook cell near the beginning removes existing files named `stage2_material_checkpoint.pt`, `stage1_checkpoint.pt`, and `fin_pinn_checkpoint.pt`. Review or skip that cell if you need to preserve any of those files before running the notebook.

## Model scope

The geometry sweep and layered temperature model use simplifying assumptions and approximations documented in the notebook. In particular, the material ranking should be treated as an exploratory model result and independently validated before using it for a real thermal design.