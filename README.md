# UDEsAnalysis

This repository is part of a larger workflow:

1. `NumericalMethodsForMaRGE` → generate trajectory data  
2. `UDEsForMaRGE` → train neural models  
3. `UDEsAnalysis` → evaluate results  


This repository provides analysis tools for evaluating Universal Differential Equations (UDEs) applied to the Maxey–Riley equations, with a focus on modeling the **history term**. This repository assumes that trajectory data has already been generated using `NumericalMethodsForMaRGE` and model predictions using `UDEsForMaRGE`.

## Overview

The project compares different trajectory predictions:

- **Reference**  
  Numerically computed solution of the full Maxey–Riley equations (including history term).  
  → Used as ground truth for training and evaluation.

- **FNN / LSTM**  
  Learned UDE models that approximate the Basset History Term.

- **WOH (Without History)**  
  Baseline model without the history term.

The models are evaluated on two different time spans:

1. **TSpan1** — Training time span (short time horizon)  

2. **TSpan2** — Extended time span used to evaluate **extrapolation capabilities**

## Folder and File Structure

The expected directory structure for each experiment is:
```bash
<experiment_directory>/  
├── <experiment_name>/  
│ ├── Datastorage/
│ │ ├── ExperimentParameters/
│ │ │ ├── MaRGEParams.json
│ │ │ └── UDEParams.json 
│ │ ├── Reference/
│ │ │ ├── Training/
│ │ │ │ ├── trajectories.hdf5
│ │ │ │ └── timesteps.hdf5
│ │ │ ├── Validation/
│ │ │ │ ├── trajectories.hdf5
│ │ │ │ └── timesteps.hdf5
│ │ │ ├── AutomatedTesting/
│ │ │ │ ├── TSpan1/
│ │ │ │ │ ├── timesteps_basset.hdf5
│ │ │ │ │ ├── timesteps.hdf5
│ │ │ │ │ ├── trajectories_basset.hdf5
│ │ │ │ │ └── trajectories.hdf5
│ │ │ │ ├── TSpan2/
│ │ │ │ │ ├── timesteps_basset.hdf5
│ │ │ │ │ ├── timesteps.hdf5
│ │ │ │ │ ├── trajectories_basset.hdf5
│ │ │ │ │ └── trajectories.hdf5
│ │ │ └── ManualTesting/
│ │ ├── FNN/
│ │ │ ├── ModelParameters/
│ │ │ │ ├── adam_save.jld2
│ │ │ │ └── bfgs_save.jld2
│ │ │ ├── Training/
│ │ │ │ ├── LossADAM.hdf5
│ │ │ │ ├── LossBFGS.hdf5
│ │ │ │ ├── TestLossADAM.hdf5
│ │ │ │ ├── TestLossBFGS.hdf5
│ │ │ │ ├── solution.hdf5
│ │ │ │ └── timesteps.hdf5
│ │ │ ├── Validation/
│ │ │ │ ├── solution.hdf5
│ │ │ │ └── timesteps.hdf5
│ │ │ ├── AutomatedTesting/
│ │ │ │ ├── TSpan1/
│ │ │ │ │ ├── basset_timesteps.hdf5
│ │ │ │ │ ├── basset_values_integrated.hdf5
│ │ │ │ │ ├── basset_values.hdf5
│ │ │ │ │ ├── solution.hdf5
│ │ │ │ │ └── timesteps.hdf5
│ │ │ │ ├── TSpan2/
│ │ │ │ │ ├── solution.hdf5
│ │ │ │ │ └── timesteps.hdf5
│ │ │ └── ManualTesting/
│ │ ├── LSTM/
│ │ │ ├── ModelParameters/
│ │ │ │ ├── adam_save.jld2
│ │ │ │ └── bfgs_save.jld2
│ │ │ ├── Training/
│ │ │ │ ├── LossADAM.hdf5
│ │ │ │ ├── LossBFGS.hdf5
│ │ │ │ ├── TestLossADAM.hdf5
│ │ │ │ ├── TestLossBFGS.hdf5
│ │ │ │ ├── solution.hdf5
│ │ │ │ └── timesteps.hdf5
│ │ │ ├── Validation/
│ │ │ │ ├── solution.hdf5
│ │ │ │ └── timesteps.hdf5
│ │ │ ├── AutomatedTesting/
│ │ │ │ ├── TSpan1/
│ │ │ │ │ ├── basset_timesteps.hdf5
│ │ │ │ │ ├── basset_values_integrated.hdf5
│ │ │ │ │ ├── basset_values.hdf5
│ │ │ │ │ ├── basset_values_integrated.hdf5
│ │ │ │ │ ├── solution.hdf5
│ │ │ │ │ └── timesteps.hdf5
│ │ │ │ ├── TSpan2/
│ │ │ │ │ ├── solution.hdf5
│ │ │ │ │ └── timesteps.hdf5
│ │ │ └── ManualTesting/
│ │ ├── WOH/
│ │ │ ├── Training/
│ │ │ │ ├── solution.hdf5
│ │ │ │ └── timesteps.hdf5
│ │ │ ├── Validation/
│ │ │ │ ├── solution.hdf5
│ │ │ │ └── timesteps.hdf5
│ │ │ ├── AutomatedTesting/
│ │ │ │ ├── TSpan1/
│ │ │ │ │ ├── solution.hdf5
│ │ │ │ │ └── timesteps.hdf5
│ │ │ │ ├── TSpan2/
│ │ │ │ │ ├── solution.hdf5
│ │ │ │ │ └── timesteps.hdf5
│ │ │ └── ManualTesting/
│ ├── Results/
│ │ ├── Figures/
│ │ └── *.txt
```

## Generated Files and Documents
All results are saved automatically in the `Data/Results` folder.

### Generated figures (`*.pdf`)
- Loss curves (ADAM + BFGS)
- Loss convergence plots for different training set sizes
- Trajectory plots
- Error-over-time plots
- Basset term visualizations
- Cluster plots (final particle positions)

### Generated analysis files (`*.txt`)
- Loss statistics (per experiment)
- Trajectory error statistics
- Cluster analysis results

## Usage
In the paper, we worked with two different fluid fields: 
- a synthetic 3D vortex field
- a field based on interpolated measurement data

Each setup has its own main script. 

### `main_exp_01.py`
In this setup, multiple runs with different training dataset sizes are performed.
Each run corresponds to a separate experiment folder, resulting in a structure such as:
```bash
<experiment_directory>/
├── <experiment_name_1>/
│ ├── Datastorage/
│ │ ├── .../
├── <experiment_name_2>/
│ ├── Datastorage/
│ │ ├── .../
├── <experiment_name_3>/
│ ├── Datastorage/
│ │ ├── .../
```
All experiment folders should be located in a common directory (`<experiment_directory>`).
The experiment names (`<experiment_name_1>`, `<experiment_name_2>`, ...) and corresponding training set sizes must be defined via the global variables:

- `EXP_NAMES`
- `TRAJ_NUMBERS`

Additionally, in the function call `run_complete_analysis`, the parameter `split_all_test_data` controls whether test data is split:

- If enabled, test trajectories in TSpan2/ are truncated to match the length of the training trajectories
- The truncated trajectories are stored in TSpan1/

Run the analysis from the `/src` directory:
```bash
python main_exp_01.py <experiment_directory>
```

### main_exp_02.py
This setup is analogous to main_exp_01.py, with the difference that no variation in training dataset size is considered.

- Only a single experiment is used
- Set `EXP_NAMES = [<experiment_name>]`
- `TRAJ_NUMBERS` is not required

Run the analysis from the `/src` directory:
```bash
python main_exp_02.py <experiment_directory>
```

### Customization

By default, all analysis methods are executed.

- `src/experiments/exp01_TZ_VORTEX_ANA.py`
- `src/experiments/exp02_EXPERIMENTAL_ANA.py`

by commenting or removing specific function calls.
