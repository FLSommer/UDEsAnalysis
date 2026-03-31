
import numpy as np
import h5py
from analysis.b05_CLUSTER_CONVERGENCE_PLOTTER import plot_final_positions_woh, plot_final_positions_woh_row
from utils.u01_PATH_GENERATOR import PathGenerator


def get_final_postions(ftle_file_path): 
    final_positions = []
    with h5py.File(ftle_file_path, "r") as file: 
        num_traj = len(file.keys()) - 1 # One Dataset is "Parameters" and not a trajectory
        for i in range(num_traj): 
            traj_key = str(i+1)
            final_positions.append(file[traj_key][-1][:3])
    return np.array(final_positions)

def calc_rel_distances(pos_ref, pos_model): 
    distances = []
    for single_pos_ref, single_pos_model in zip(pos_ref, pos_model): 
        dist = np.sqrt(((single_pos_ref[0] - single_pos_model[0]) ** 2) + ((single_pos_ref[1] - single_pos_model[1]) ** 2) + ((single_pos_ref[2] - single_pos_model[2]) ** 2)) 
        ref_len = np.sqrt((single_pos_ref[0] ** 2) + (single_pos_ref[1] ** 2) + (single_pos_ref[2] ** 2)) 
        distances.append(dist/ref_len)
    np_distances = np.array(distances)
    return (np.min(np_distances), np.max(np_distances), np.mean(np_distances))

def write_cluster_distances_to_file(path_to_eval_file, distances_fnn, distances_lstm, distances_woh, experiment_names): 
    with open(path_to_eval_file, "w") as f: 

        f.write("###########################################\n")
        f.write(f"##      Results Cluster Analysis         ##\n")
        f.write("###########################################\n\n")
        for fnn, lstm, woh, name in zip(distances_fnn, distances_lstm, distances_woh, experiment_names): 
            f.write(f"#########{name}########\n")
            f.write(f"--------FNN--------\n")
            f.write(f"Min: {fnn[0]}\n")
            f.write(f"Max: {fnn[1]}\n")
            f.write(f"Avg: {fnn[2]}\n")
            f.write(f"--------LSTM--------\n")
            f.write(f"Min: {lstm[0]}\n")
            f.write(f"Max: {lstm[1]}\n")
            f.write(f"Avg: {lstm[2]}\n")
            f.write(f"--------WOH--------\n")
            f.write(f"Min: {woh[0]}\n")
            f.write(f"Max: {woh[1]}\n")
            f.write(f"Avg: {woh[2]}\n")
            f.write(f"########################\n\n\n")



def run_cluster_analysis(root_folder, experiment_subset):
    path_generator = PathGenerator(base_path = root_folder)
    analysisinfo_file_path = path_generator.get_cluster_analysisinfo_file_paths(root_folder)
    cluster_convergence_path = path_generator.get_cluster_convergence_path(root_folder)
    distances_fnn, distances_lstm, distances_woh = [], [], []
    
    for experiment_name in experiment_subset:
        ref_ftle_traj, _, woh_ftle_traj, _, fnn_ftle_traj, _, lstm_ftle_traj, _ = path_generator.get_test_paths_for_clustering(experiment_name)

        final_pos_ref = get_final_postions(ref_ftle_traj)
        final_pos_woh = get_final_postions(woh_ftle_traj)
        final_pos_fnn = get_final_postions(fnn_ftle_traj)
        final_pos_lstm = get_final_postions(lstm_ftle_traj)

        distances_woh.append(calc_rel_distances(final_pos_ref, final_pos_woh))
        distances_fnn.append(calc_rel_distances(final_pos_ref, final_pos_fnn))
        distances_lstm.append(calc_rel_distances(final_pos_ref, final_pos_lstm))

    write_cluster_distances_to_file(analysisinfo_file_path, distances_fnn, distances_lstm, distances_woh, experiment_subset)
 
    if len(experiment_subset) == 1: 
        plot_final_positions_woh_row(root_folder, experiment_subset, save_path=cluster_convergence_path, show_plot=False)
    else: 
        plot_final_positions_woh(root_folder, experiment_subset, save_path=cluster_convergence_path)

