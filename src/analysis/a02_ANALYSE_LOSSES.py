import os
import h5py

from analysis.b01_LOSS_PLOTTER import plot_loss_vs_samples, plot_losses, plot_losses_without_bfgs
from analysis.c01_ERROR_CALC import ErrorCalc
from utils.u01_PATH_GENERATOR import PathGenerator
from utils.u03_LOSS_PICKER import  LossPaths, write_losses_for_single_exp, write_losses_for_loss_convergence

from analysis.a00_SHARED_VARIABLE import COLORS, LINESTYLES

error_calc = ErrorCalc()

def loss_conv_main(root_folder, experiment_names, traj_numbers = []): 
    path_generator = PathGenerator(base_path = root_folder)
    last_losses, _ = path_generator.get_loss_convergence_path()
    if traj_numbers: 
        plot_loss_convergence_traj_numbers(root_folder, experiment_names, traj_numbers, last_losses, get_last_experimental_losses)
    else: 
        plot_loss_convergence(root_folder, experiment_names, last_losses, get_last_experimental_losses)


def plot_loss_convergence(root_folder, experiment_names, save_path, metric_function : callable):
    def extract_suffix_number(text : str, suffix_numbers = []): 
        digits = [str(i) for i in range(10)]
        if len(text) == 0 or (not text[-1] in digits): 
            suffix_numbers.reverse()
            return "".join(suffix_numbers)
        suffix_numbers.append(text[-1])
        return extract_suffix_number(text[:-1], suffix_numbers)
    path_generator = PathGenerator(root_folder)
    fnn_train_vals, fnn_test_vals, lstm_train_vals, lstm_test_vals,  = [], [], [], []
    exp_numbers = []
    for experiment_name in experiment_names: 
        exp_numbers.append(extract_suffix_number(experiment_name, suffix_numbers = []))
        fnn_train, fnn_test, lstm_train, lstm_test = metric_function(root_folder, experiment_name)
        fnn_train_vals.append(fnn_train)
        fnn_test_vals.append(fnn_test)
        lstm_train_vals.append(lstm_train)
        lstm_test_vals.append(lstm_test)
    all_plot_vals = [fnn_train_vals, lstm_train_vals, fnn_test_vals, lstm_test_vals]
    legend = ["FNN Train", "LSTM Train", "FNN Val.", "LSTM Val."]
    colors = COLORS[:len(all_plot_vals)]
    lineStyles = LINESTYLES
    plot_loss_vs_samples(all_plot_vals, exp_numbers, colors, lineStyles, legend, save_path=save_path)
    # Write Statistics file
    _, loss_convergence_info_file_path = path_generator.get_loss_info_file_paths(experiment_name="")
    write_losses_for_loss_convergence(fnn_train_vals, fnn_test_vals, lstm_train_vals, lstm_test_vals, exp_numbers, loss_convergence_info_file_path)

def plot_loss_convergence_traj_numbers(root_folder, experiment_names, traj_numbers, save_path, metric_function : callable):
    def extract_suffix_number(text : str, suffix_numbers = []): 
        digits = [str(i) for i in range(10)]
        if len(text) == 0 or (not text[-1] in digits): 
            suffix_numbers.reverse()
            return "".join(suffix_numbers)
        suffix_numbers.append(text[-1])
        return extract_suffix_number(text[:-1], suffix_numbers)
    path_generator = PathGenerator(root_folder)
    fnn_train_vals, fnn_test_vals, lstm_train_vals, lstm_test_vals,  = [], [], [], []
    exp_numbers = []
    for experiment_name, traj_number in zip(experiment_names, traj_numbers): 
        exp_numbers.append(str(traj_number))
        fnn_train, fnn_test, lstm_train, lstm_test = metric_function(root_folder, experiment_name)
        fnn_train_vals.append(fnn_train)
        fnn_test_vals.append(fnn_test)
        lstm_train_vals.append(lstm_train)
        lstm_test_vals.append(lstm_test)
    all_plot_vals = [fnn_train_vals, lstm_train_vals, fnn_test_vals, lstm_test_vals]
    legend = ["FNN Train", "LSTM Train", "FNN Val.", "LSTM Val."]
    colors = COLORS[:len(all_plot_vals)]
    lineStyles = LINESTYLES
    plot_loss_vs_samples(all_plot_vals, exp_numbers, colors, lineStyles, legend, save_path=save_path)
    # Write Statistics file
    _, loss_convergence_info_file_path = path_generator.get_loss_info_file_paths(experiment_name="")
    write_losses_for_loss_convergence(fnn_train_vals, fnn_test_vals, lstm_train_vals, lstm_test_vals, exp_numbers, loss_convergence_info_file_path)

#Helper function: Metric 1: Last loss
def get_last_experimental_losses(root_folder, experiment_name):
    def get_last_loss(loss_path): 
        with h5py.File(loss_path, "r") as loss_file: 
            return loss_file["losses"][-1]
    path_generator = PathGenerator(root_folder)
    _, _, fnn_bfgs_train, fnn_bfgs_test, _, _, lstm_bfgs_train, lstm_bfgs_test = path_generator.get_loss_paths(experiment_name)
    
    fnn_train = get_last_loss(fnn_bfgs_train)
    fnn_test = get_last_loss(fnn_bfgs_test)
    lstm_train = get_last_loss(lstm_bfgs_train)
    lstm_test = get_last_loss(lstm_bfgs_test)
    
    return fnn_train, fnn_test, lstm_train, lstm_test

#Helper function: Metric 2: Average rel. distance (metric from error_calc)
def get_avg_distances(root_folder, experiment_name):

    base_path = os.path.join(root_folder, experiment_name, "Datastorage")
    path_generator = PathGenerator(base_path)
    ref_train, _, _,_, ref_tspan1, _, _, _ = path_generator.get_ref_paths()
    fnn_train, _, _ ,_, fnn_tspan1, _, _, _ = path_generator.get_fnn_paths()
    lstm_train, _, _, _, lstm_tspan1, _, _, _ = path_generator.get_lstm_paths()
    
    average_dist_fnn_train, _, _, _, _ = error_calc.error_calc_routine_1(fnn_train, ref_train, "", title="Results - FNN", open_mode="w")
    average_dist_lstm_train, _, _, _, _ = error_calc.error_calc_routine_1(lstm_train, ref_train, "", title="Results - LSTM", open_mode="a")
        
    average_dist_fnn_test, _, _, _, _ = error_calc.error_calc_routine_1(fnn_tspan1, ref_tspan1, "", title="Results - FNN", open_mode="w")
    average_dist_lstm_test, _, _, _, _ = error_calc.error_calc_routine_1(lstm_tspan1, ref_tspan1, "", title="Results - LSTM", open_mode="a")
    return average_dist_fnn_train, average_dist_fnn_test, average_dist_lstm_train, average_dist_lstm_test

def plot_all_training_curves(root_folder, experiment_names, epochs_adam, epochs_bfgs): 
    
    path_generator = PathGenerator(base_path = root_folder)
    for experiment_name in experiment_names: 
        #[[adam_train, bfgs_train], [adam_test, bfgs_test]]
        fnn_adam_train, fnn_adam_test, fnn_bfgs_train, fnn_bfgs_test, lstm_adam_train, lstm_adam_test, lstm_bfgs_train, lstm_bfgs_test = path_generator.get_loss_paths(experiment_name)
        loss_fig_path = path_generator.get_loss_fig_path(experiment_name)
        path_array = [[fnn_adam_train, fnn_bfgs_train], [lstm_adam_train, lstm_bfgs_train], [fnn_adam_test, fnn_bfgs_test], [lstm_adam_test, lstm_bfgs_test]]
        legend = ["FNN Train", "LSTM Train", "FNN Val.", "LSTM Val."]
        # Plot Losses
        plot_losses(path_array, legend, COLORS, LINESTYLES, save_path = loss_fig_path, show_plot= False, epochs_adam = epochs_adam, epochs_bfgs = epochs_bfgs)

        # Write Statistics file
        loss_paths = LossPaths(
            name = experiment_name, 
            path_fnn_adam_train = fnn_adam_train, 
            path_fnn_adam_val = fnn_adam_test, 
            path_fnn_bfgs_train = fnn_bfgs_train, 
            path_fnn_bfgs_val = fnn_bfgs_test, 
            path_lstm_adam_train = lstm_adam_train, 
            path_lstm_adam_val = lstm_adam_test, 
            path_lstm_bfgs_train = lstm_bfgs_train, 
            path_lstm_bfgs_val = lstm_bfgs_test, 
        )
        output_path, _ = path_generator.get_loss_info_file_paths(experiment_name=experiment_name)
        write_losses_for_single_exp(loss_paths=loss_paths, output_path=output_path)


def plot_all_training_curves_without_bfgs(root_folder, experiment_names): 
    path_generator = PathGenerator(base_path = root_folder)
    for experiment_name in experiment_names: 
        #[[adam_train, bfgs_train], [adam_test, bfgs_test]]
        fnn_adam_train, fnn_adam_test, fnn_bfgs_train, fnn_bfgs_test, lstm_adam_train, lstm_adam_test, lstm_bfgs_train, lstm_bfgs_test = path_generator.get_loss_paths(experiment_name)
        loss_fig_path = path_generator.get_loss_fig_path(experiment_name)
        path_array = [[fnn_adam_train, fnn_bfgs_train], [lstm_adam_train, lstm_bfgs_train], [fnn_adam_test, fnn_bfgs_test], [lstm_adam_test, lstm_bfgs_test]]
        legend = ["FNN Train", "LSTM Train", "FNN Test", "LSTM Test"]
        plot_losses_without_bfgs(path_array, legend, COLORS, LINESTYLES, save_path = loss_fig_path, show_plot= False)