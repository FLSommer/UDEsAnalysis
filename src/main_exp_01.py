import argparse
import os
from pathlib import Path

from experiments.exp01_TZ_VORTEX_ANA import TZVortexExp

# Main file for analyzing the tz-vortex-field
# Needs root folder with experiments data: 
# >>> python3 main_exp_01.py <experiments_root_path>

# MARK: Setting: 
# Change expirmentfolder name
EXP_NAMES = ["exp01_1503_no1a_1_traj", "exp01_1503_no1a_5_traj", "exp01_1503_no1a_10_traj", "exp01_1503_no1a_25_traj", "exp01_1503_no1a_50_traj", "exp01_1503_no1a_100_traj"]
TRAJ_NUMBERS = ["1", "5", "10", "25", "50", "100"]

def parse_args() -> argparse.Namespace: 
    """
    Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed arguments containing the analysis root path.
    """
    p = argparse.ArgumentParser()

    p.add_argument(
        "main_path_analysis", 
        type = Path, 
    )
    return p.parse_args()

if __name__ == "__main__":
    params = parse_args()
    main_path_analysis = params.main_path_analysis
    json_path = os.path.join(main_path_analysis, f"{EXP_NAMES[0]}/Datastorage/ExperimentParameters/MaRGEParams.json")
    json_path_ude = os.path.join(main_path_analysis, f"{EXP_NAMES[0]}/Datastorage/ExperimentParameters/UDEParams.json")
    print("Test main path analysis: ", main_path_analysis)
    exp = TZVortexExp(main_path_analysis = main_path_analysis, json_path = json_path, json_path_ude=json_path_ude, experiment_names_analysis = EXP_NAMES, traj_numbers=TRAJ_NUMBERS)
    exp.run_complete_analysis(split_all_test_data = False)

