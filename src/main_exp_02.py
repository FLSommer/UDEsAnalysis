# Main file for analyzing the experimental-field-field
import argparse
import os
from pathlib import Path
from experiments.exp02_EXPERIMENTAL_ANA import ExperimentalExp


# Main file for analyzing the experimental-field
# Needs root folder with experiments data: 
# >>> python3 main_exp_02.py <experiments_root_path>

# MARK: Setting: 
# Change expirmentfolder name
EXP_NAMES =  ["exp02_1303_rm_tspan2"]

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
    exp = ExperimentalExp(main_path_analysis = main_path_analysis, json_path = json_path, experiment_names_analysis = EXP_NAMES)
    exp.run_complete_analysis(key = "6", split_all_test_data = False)
