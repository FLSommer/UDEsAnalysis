from analysis.a02_ANALYSE_LOSSES import loss_conv_main, plot_all_training_curves, plot_all_training_curves_without_bfgs
from analysis.a03_ANALYSE_TRAJECTORIES import analyse_four_comparisons, analyse_basset_distribution_best, analyse_four_comparisons_extrapolation, error_over_time
from analysis.a04_ANALYSE_POSITIONS import run_cluster_analysis
from analysis.a05_ANALYSE_FIELDS import plot_fluid_field

class Analyser_main(): 
    def __init__(self, root_folder, experiment_names): 
        self.root_folder = root_folder
        self.experiment_names = experiment_names
    
    def analyse_fluid_field(self, vel_field, field_name):
        plot_fluid_field(vel_field, self.root_folder, field_name)

    def analyse_convergence(self, traj_numbers = []): 
        loss_conv_main(self.root_folder, self.experiment_names, traj_numbers)

    def analyse_all_losses(self, epochs_adam = 300, epochs_bfgs = 200): 
        plot_all_training_curves(self.root_folder, self.experiment_names, epochs_adam = epochs_adam, epochs_bfgs = epochs_bfgs)

    def analyse_all_losses_without_bfgs(self): 
        plot_all_training_curves_without_bfgs(self.root_folder, self.experiment_names)
    
    # Default is -1 -> indicating the last experiment
    def analyse_trajectories(self, experiment_index = -1, key = "1"): 
        analyse_four_comparisons(self.root_folder, self.experiment_names[experiment_index], key = key)
    
    def analyse_trajectories_extrapolation(self, experiment_index = -1, key = 1): 
        analyse_four_comparisons_extrapolation(self.root_folder, self.experiment_names[experiment_index], key = key)
    
    def analyse_basset_distribution(self, experiment_index = -1, key = "1"): 
        analyse_basset_distribution_best(self.root_folder, self.experiment_names[experiment_index], key = key)
    
    def analyse_final_position_clustering(self, experiment_subset = []): 
        if not experiment_subset: 
            experiment_subset = self.experiment_names
        run_cluster_analysis(self.root_folder, experiment_subset)

    # keys = None uses all keys in the hdf5 file
    def analyse_error_over_time(self, experiment_index = -1, keys = None):
        error_over_time(self.root_folder, self.experiment_names[experiment_index], keys = keys)
        


    
