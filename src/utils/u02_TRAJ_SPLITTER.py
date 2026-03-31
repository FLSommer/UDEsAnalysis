import h5py
from pathlib import Path

def split_testdata_into_timespans(path_training_timesteps, path_exptrapolation_trajectories, path_testing_timesteps, path_testing_trajectories):
    """
    Split extrapolation trajectories into training-length test data.

    Parameters
    ----------
    path_training_timesteps : str
        Path to training timestep file.
    path_exptrapolation_trajectories : str
        Path to full extrapolation trajectories.
    path_testing_timesteps : str
        Output path for truncated timesteps.
    path_testing_trajectories : str
        Output path for truncated trajectories.

    Notes
    -----
    - Copies training timesteps to create test timesteps.
    - Truncates extrapolation trajectories to training length.
    - Overwrites existing output files if necessary.
    """
    with h5py.File(path_training_timesteps, "r") as train_timesteps:
        num_train_timesteps = len(train_timesteps["timesteps"][:])
        with h5py.File(path_testing_timesteps, "w") as test_timesteps:
            test_timesteps.create_dataset("timesteps", data = train_timesteps["timesteps"][:])
            if train_timesteps.get("Parameters", None):
                test_timesteps.create_dataset("Parameters", data = train_timesteps["Parameters"])
    
    with h5py.File(path_exptrapolation_trajectories, "r") as extrapol_trajectories:
        num_traj = len(extrapol_trajectories.keys()) - 1
        if Path(path_testing_trajectories).is_file(): 
            print(f"Warning: {path_testing_trajectories} already exists: Overwriting existing file.")
        else: 
            print(f"{path_testing_trajectories} does not exist yet. Creating new file.")
        with h5py.File(path_testing_trajectories, "w") as test_trajectories:
            test_trajectories.create_dataset("Parameters", data=extrapol_trajectories["Parameters"])
            for key in range(1, num_traj + 1): 
                test_trajectories.create_dataset(str(key), data=extrapol_trajectories[str(key)][:num_train_timesteps])