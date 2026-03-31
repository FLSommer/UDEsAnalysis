import os
import h5py
import numpy as np

from analysis.a00_SHARED_VARIABLE import COLORS_MODEL_COMP_ALL
from analysis.b02_TRAJECTORY_PLOTTER import plot_four_comparisons_walls, comparison_coordinate_splitted_stacked
from analysis.b04_BASSET_DISTRIBUTION_PLOT import plot_double_basset_distribution_comparison_stacked
from analysis.b01_LOSS_PLOTTER import plot_error_over_time
from analysis.c01_ERROR_CALC import ErrorCalc
from utils.u01_PATH_GENERATOR import PathGenerator

error_calc = ErrorCalc()

#Basically the same method as above. But here we plot them in one plot
def analyse_four_comparisons(root_folder, experiment_name, key = "1"): 
    base_path = os.path.join(root_folder, experiment_name, "Datastorage")
    path_generator = PathGenerator(base_path)
    
    _, _, _,_, ref_tspan1, ref_tspan1_timesteps, _, _ = path_generator.get_ref_paths()
    _, _, _ ,_, fnn_tspan1, _, _, _ = path_generator.get_fnn_paths()
    _, _, _, _, lstm_tspan1, _, _, _ = path_generator.get_lstm_paths()
    _, _, _, _,  woh_tspan1, _,  _, _ = path_generator.get_woh_paths()

    info_file_path = path_generator.get_info_file_paths(root_folder=root_folder, experiment_name = experiment_name)
    trajectories_2D_path, trajectories_3D_path = path_generator.get_four_trajectories_path(experiment_name=experiment_name, root_folder=root_folder)
    
        
    _, _, min_particle_number_fnn_test, _, max_particle_number_fnn_test = error_calc.error_calc_routine_1(fnn_tspan1, ref_tspan1, info_file_path, title="Results - FNN", open_mode="w", write_output = True)
    error_calc.append_comparison_distance(fnn_tspan1, lstm_tspan1, ref_tspan1, min_particle_number_fnn_test, info_file_path, model_name= "FNN Best")
    error_calc.append_comparison_distance(fnn_tspan1, lstm_tspan1, ref_tspan1, max_particle_number_fnn_test, info_file_path, model_name= "FNN Worst")
    _, _, min_particle_number_lstm_test, _, max_particle_number_lstm_test = error_calc.error_calc_routine_1(lstm_tspan1, ref_tspan1, info_file_path, title="Results - LSTM", open_mode="a", write_output = True)
    
    # Change order of paths -> LSTM is now ude reference
    error_calc.append_comparison_distance(lstm_tspan1, fnn_tspan1, ref_tspan1, min_particle_number_lstm_test, info_file_path, model_name= "LSTM Best")
    error_calc.append_comparison_distance(lstm_tspan1, fnn_tspan1, ref_tspan1, max_particle_number_lstm_test, info_file_path, model_name= "LSTM Worst")
    error_calc.error_calc_routine_1(woh_tspan1, ref_tspan1, info_file_path, title="Results - WOH", open_mode="a", write_output = True)

    legend = ["Reference Solution", "FNN", "LSTM"]
    keys = [str(min_particle_number_fnn_test), str(max_particle_number_fnn_test), str(min_particle_number_lstm_test), str(max_particle_number_lstm_test)]
    all_colors = [COLORS_MODEL_COMP_ALL, COLORS_MODEL_COMP_ALL, COLORS_MODEL_COMP_ALL, COLORS_MODEL_COMP_ALL]

    plot_four_comparisons_walls([ref_tspan1, fnn_tspan1, lstm_tspan1], legend, keys,  "title", all_colors= all_colors, save_path = trajectories_3D_path, show_plot = False)

    comparison_coordinate_splitted_stacked([ref_tspan1, fnn_tspan1, lstm_tspan1, woh_tspan1], ref_tspan1_timesteps, key, ["Reference", "FNN", "LSTM", "WOH"], save_path=trajectories_2D_path, show_plot = False)
    
    
def analyse_four_comparisons_extrapolation(root_folder, experiment_name, key = 1): 
    base_path = os.path.join(root_folder, experiment_name, "Datastorage")
    path_generator = PathGenerator(base_path)
    
    _, _, _,_, _, _, ref_tspan2, ref_tspan2_timesteps = path_generator.get_ref_paths()
    _, _, _,_, _, _, fnn_tspan2, _= path_generator.get_fnn_paths()
    _, _, _, _, _, _, lstm_tspan2, _ = path_generator.get_lstm_paths()
    _, _, _, _,  _, _,  woh_tspan2, _ = path_generator.get_woh_paths()

    info_file_path = path_generator.get_info_file_paths_extrapolation(root_folder=root_folder, experiment_name = experiment_name)
    trajectories_2D_path, trajectories_3D_path = path_generator.get_four_trajectories_path_extrapolation(experiment_name=experiment_name, root_folder=root_folder)

    _, _, min_particle_number_fnn_test, _, max_particle_number_fnn_test = error_calc.error_calc_routine_1(fnn_tspan2, ref_tspan2, info_file_path, title="Results - FNN - Extrapolation in time", open_mode="w", write_output = True)

    error_calc.append_comparison_distance(fnn_tspan2, lstm_tspan2, ref_tspan2, min_particle_number_fnn_test, info_file_path, model_name= "FNN Best")
    error_calc.append_comparison_distance(fnn_tspan2, lstm_tspan2, ref_tspan2, max_particle_number_fnn_test, info_file_path, model_name= "FNN Worst")
    _, _, min_particle_number_lstm_test, _, max_particle_number_lstm_test = error_calc.error_calc_routine_1(lstm_tspan2, ref_tspan2, info_file_path, title="Results - LSTM - Extrapolation in time", open_mode="a", write_output = True)
    # Change order of paths -> LSTM is now ude reference
    error_calc.append_comparison_distance(lstm_tspan2, fnn_tspan2, ref_tspan2, min_particle_number_lstm_test, info_file_path, model_name= "LSTM Best")
    error_calc.append_comparison_distance(lstm_tspan2, fnn_tspan2, ref_tspan2, max_particle_number_lstm_test, info_file_path, model_name= "LSTM Worst")
    error_calc.error_calc_routine_1(woh_tspan2, ref_tspan2, info_file_path, title="Results - WOH", open_mode="a", write_output = True)
    legend = ["Reference Solution", "FNN", "LSTM"]

    keys = [str(min_particle_number_fnn_test), str(max_particle_number_fnn_test), str(min_particle_number_lstm_test), str(max_particle_number_lstm_test)]
    all_colors = [COLORS_MODEL_COMP_ALL, COLORS_MODEL_COMP_ALL, COLORS_MODEL_COMP_ALL, COLORS_MODEL_COMP_ALL]
     
    plot_four_comparisons_walls([ref_tspan2, fnn_tspan2, lstm_tspan2], legend, keys,  "title", all_colors= all_colors, save_path = trajectories_3D_path, show_plot = False)
    # Including WOH Solution
    comparison_coordinate_splitted_stacked([ref_tspan2, fnn_tspan2, lstm_tspan2, woh_tspan2], ref_tspan2_timesteps, str(key), ["Reference", "FNN", "LSTM", "WOH"], save_path=trajectories_2D_path)
    

def analyse_basset_distribution_best(root_folder, experiment_name, key): 
    base_path = os.path.join(root_folder, experiment_name, "Datastorage")
    path_generator = PathGenerator(base_path)
    
    _, _, _, _, _, ref_tspan1_timesteps, _, _ = path_generator.get_ref_paths()
    _, _, _ ,_, _, _, _, _ = path_generator.get_fnn_paths()
    _, _, _, _, _, _, _, _ = path_generator.get_lstm_paths()
    basset_ref_tspan_1, basset_fnn_tspan_1, basset_lstm_tspan_1 = path_generator.get_basset_paths()

    _, _, basset_comparison = path_generator.get_basset_fig_paths(root_folder, experiment_name)

    print("Plotting for key = ", key)
    plot_double_basset_distribution_comparison_stacked(path_list_traj = [basset_ref_tspan_1, basset_fnn_tspan_1, basset_lstm_tspan_1] , path_timesteps = ref_tspan1_timesteps, key = str(key), legend=["Reference", "FNN", "LSTM"], save_path = basset_comparison, show_plot = False)


def error_over_time(root_folder, experiment_name, keys): 
    error_calc = ErrorCalc()
    base_path = os.path.join(root_folder, experiment_name, "Datastorage")
    path_generator = PathGenerator(base_path)
    
    _, _, _,_, _,ref_tspan1_timesteps,  ref_tspan2, ref_tspan2_timesteps = path_generator.get_ref_paths()
    _, _, _,_, _, _, fnn_tspan2, _= path_generator.get_fnn_paths()
    _, _, _, _, _, _, lstm_tspan2, _ = path_generator.get_lstm_paths()
    _, _, _, _,  _, _,  woh_tspan2, _ = path_generator.get_woh_paths()
    
    # norm = maxc eucl. distance over all positions
    distances_fnn = error_calc.calc_error_keys(keys = keys, path_ude_pred = fnn_tspan2, path_reference_sol = ref_tspan2)
    distances_lstm = error_calc.calc_error_keys(keys = keys, path_ude_pred = lstm_tspan2, path_reference_sol = ref_tspan2)
    distances_woh = error_calc.calc_error_keys(keys = keys, path_ude_pred = woh_tspan2, path_reference_sol = ref_tspan2)

    # Alternative: norm = eucl. position at this point
    # distances_fnn = error_calc.calc_error_over_time(keys = keys, path_ude_pred = fnn_tspan2, path_reference_sol = ref_tspan2)
    # distances_lstm = error_calc.calc_error_over_time(keys = keys, path_ude_pred = lstm_tspan2, path_reference_sol = ref_tspan2)
    # distances_woh = error_calc.calc_error_over_time(keys = keys, path_ude_pred = woh_tspan2, path_reference_sol = ref_tspan2)

    save_path =path_generator.get_path_error_over_time_fig_path(root_folder, experiment_name)

    with h5py.File(ref_tspan1_timesteps, "r") as tspan1: 
        timesteps_tspan_1 = np.array(tspan1["timesteps"])

    with h5py.File(ref_tspan2_timesteps, "r") as tspan2: 
        timesteps_tspan_2 = np.array(tspan2["timesteps"])

    #
    # average over all distances
    # 
    average_fnn = [sum(values) / len(values) for values in zip(*distances_fnn)]
    average_lstm = [sum(values) / len(values) for values in zip(*distances_lstm)]
    average_woh = [sum(values) / len(values) for values in zip(*distances_woh)]

    plot_error_over_time(average_fnn, average_lstm, average_woh, timesteps_tspan_1=timesteps_tspan_1, timesteps_tspan_2=timesteps_tspan_2, save_path=save_path) 
