import os

class PathGenerator(): 
    """
    Utility class for generating standardized file paths for experiments.

    Parameters
    ----------
    base_path : str
        Root directory of the experiment or dataset.

    Notes
    -----
    - Provides centralized access to all file and figure paths.
    - Encapsulates directory structure for Reference, FNN, LSTM, and WOH data.
    - Reduces hardcoded paths and ensures consistent naming across the project.
    """
    def __init__(self, base_path):
        """
        Initialize path generator.

        Parameters
        ----------
        base_path : str
            Root directory for all generated paths.
        """
        self.base_path = base_path
        self.figure_format = "pdf"
    
    def get_interpolation_paths(self, root_path = ""):
        if not root_path: 
            root_path = self.base_path
        raw_data_path = os.path.join(root_path, "FieldData/raw")
        interpolation_base_path = os.path.join(root_path, "FieldData")
        interpolation_grid_path = os.path.join(root_path, "FieldData/grid.hdf5")
        interpolation_obj_dir = os.path.join(root_path, "FieldData/obj")
        return raw_data_path, interpolation_base_path, interpolation_grid_path, interpolation_obj_dir
    
    def get_ref_paths(self): 
        ref_train = os.path.join(self.base_path, "Reference/Training/trajectories.hdf5")
        ref_train_timesteps = os.path.join(self.base_path, "Reference/Training/timesteps.hdf5")

        ref_validation = os.path.join(self.base_path, "Reference/Validation/trajectories.hdf5")
        ref_validation_timesteps = os.path.join(self.base_path, "Reference/Validation/timesteps.hdf5")

        ref_tspan1 = os.path.join(self.base_path, "Reference/AutomatedTesting/TSpan1/trajectories.hdf5")
        ref_tspan1_timesteps = os.path.join(self.base_path, "Reference/AutomatedTesting/TSpan1/timesteps.hdf5")
        ref_tspan2 = os.path.join(self.base_path, "Reference/AutomatedTesting/TSpan2/trajectories.hdf5")
        ref_tspan2_timesteps = os.path.join(self.base_path, "Reference/AutomatedTesting/TSpan2/timesteps.hdf5")

        return ref_train, ref_train_timesteps, ref_validation,ref_validation_timesteps, ref_tspan1, ref_tspan1_timesteps, ref_tspan2, ref_tspan2_timesteps

    def get_ref_paths_subcube(self): 
        ref_train = os.path.join(self.base_path, "Reference/Training/trajectories_subcube.hdf5")
        ref_train_timesteps = os.path.join(self.base_path, "Reference/Training/timesteps_subcube.hdf5")
        ref_test = os.path.join(self.base_path, "Reference/AutomatedTesting/TSpan1/trajectories_subcube.hdf5")
        ref_test_timesteps = os.path.join(self.base_path, "Reference/AutomatedTesting/TSpan1/timesteps_subcube.hdf5")

        return ref_train, ref_train_timesteps, ref_test, ref_test_timesteps
    
    def get_woh_paths(self): 
        woh_train = os.path.join(self.base_path, "WOH/Training/solution.hdf5")
        woh_train_timesteps = os.path.join(self.base_path, "WOH/Training/timesteps.hdf5")

        woh_validation = os.path.join(self.base_path, "WOH/Validation/trajectories.hdf5")
        woh_validation_timesteps = os.path.join(self.base_path, "WOH/Validation/timesteps.hdf5")
        woh_tspan1 = os.path.join(self.base_path, "WOH/AutomatedTesting/TSpan1/solution.hdf5")
        woh_tspan1_timesteps = os.path.join(self.base_path, "WOH/AutomatedTesting/TSpan1/timesteps.hdf5")
        woh_tspan2 = os.path.join(self.base_path, "WOH/AutomatedTesting/TSpan2/solution.hdf5")
        woh_tspan2_timesteps = os.path.join(self.base_path, "WOH/AutomatedTesting/TSpan2/timesteps.hdf5")
        return woh_train, woh_train_timesteps, woh_validation, woh_validation_timesteps,  woh_tspan1, woh_tspan1_timesteps,  woh_tspan2, woh_tspan2_timesteps
    
    def get_fnn_paths(self): 
        fnn_train = os.path.join(self.base_path, "FNN/Training/solution.hdf5")
        fnn_train_timesteps = os.path.join(self.base_path, "FNN/Training/timesteps.hdf5")
        
        fnn_validation = os.path.join(self.base_path, "FNN/Validation/trajectories.hdf5")
        fnn_validation_timesteps = os.path.join(self.base_path, "FNN/Validation/timesteps.hdf5")

        fnn_tspan1 = os.path.join(self.base_path, "FNN/AutomatedTesting/TSpan1/solution.hdf5")
        fnn_tspan1_timesteps = os.path.join(self.base_path, "FNN/AutomatedTesting/TSpan1/timesteps.hdf5")
        fnn_tspan2 = os.path.join(self.base_path, "FNN/AutomatedTesting/TSpan2/solution.hdf5")
        fnn_tspan2_timesteps = os.path.join(self.base_path, "FNN/AutomatedTesting/TSpan2/timesteps.hdf5")
        return fnn_train, fnn_train_timesteps, fnn_validation ,fnn_validation_timesteps, fnn_tspan1, fnn_tspan1_timesteps, fnn_tspan2, fnn_tspan2_timesteps

    def get_lstm_paths(self): 
        lstm_train = os.path.join(self.base_path, "LSTM/Training/solution.hdf5")
        lstm_train_timesteps = os.path.join(self.base_path, "LSTM/Training/timesteps.hdf5")

        lstm_validation = os.path.join(self.base_path, "LSTM/Validation/trajectories.hdf5")
        lstm_validation_timesteps = os.path.join(self.base_path, "LSTM/Validation/timesteps.hdf5")

        lstm_tspan1 = os.path.join(self.base_path, "LSTM/AutomatedTesting/TSpan1/solution.hdf5")
        lstm_tspan1_timesteps = os.path.join(self.base_path, "LSTM/AutomatedTesting/TSpan1/timesteps.hdf5")
        lstm_tspan2 = os.path.join(self.base_path, "LSTM/AutomatedTesting/TSpan2/solution.hdf5")
        lstm_tspan2_timesteps = os.path.join(self.base_path, "LSTM/AutomatedTesting/TSpan2/timesteps.hdf5")
        return lstm_train, lstm_train_timesteps, lstm_validation, lstm_validation_timesteps, lstm_tspan1, lstm_tspan1_timesteps, lstm_tspan2, lstm_tspan2_timesteps
    
    def get_ftle_traj_paths(self): 
        ref_ftle_traj = os.path.join(self.base_path, "Reference/FTLE/Trajectories/trajectories.hdf5")
        ref_ftle_timesteps = os.path.join(self.base_path, "Reference/FTLE/Trajectories/timesteps.hdf5")

        woh_ftle_traj = os.path.join(self.base_path, "WOH/FTLE/Trajectories/trajectories.hdf5")
        woh_ftle_timesteps = os.path.join(self.base_path, "WOH/FTLE/Trajectories/timesteps.hdf5")

        fnn_ftle_traj = os.path.join(self.base_path, "FNN/FTLE/Trajectories/trajectories.hdf5")
        fnn_ftle_timesteps = os.path.join(self.base_path, "FNN/FTLE/Trajectories/timesteps.hdf5")

        lstm_ftle_traj = os.path.join(self.base_path, "LSTM/FTLE/Trajectories/trajectories.hdf5")
        lstm_ftle_timesteps = os.path.join(self.base_path, "LSTM/FTLE/Trajectories/timesteps.hdf5")
        
        return ref_ftle_traj, ref_ftle_timesteps, woh_ftle_traj, woh_ftle_timesteps, fnn_ftle_traj, fnn_ftle_timesteps, lstm_ftle_traj, lstm_ftle_timesteps
    
    def get_ftle_traj_analysis_paths(self, experiment_name): 
        ref_ftle_traj = os.path.join(self.base_path, experiment_name,"Datastorage/Reference/FTLE/Trajectories/trajectories.hdf5")
        ref_ftle_timesteps = os.path.join(self.base_path, experiment_name, "Datastorage/Reference/FTLE/Trajectories/timesteps.hdf5")

        woh_ftle_traj = os.path.join(self.base_path, experiment_name, "Datastorage/WOH/FTLE/Trajectories/trajectories.hdf5")
        woh_ftle_timesteps = os.path.join(self.base_path, experiment_name, "Datastorage/WOH/FTLE/Trajectories/timesteps.hdf5")

        fnn_ftle_traj = os.path.join(self.base_path, experiment_name, "Datastorage/FNN/FTLE/Trajectories/trajectories.hdf5")
        fnn_ftle_timesteps = os.path.join(self.base_path, experiment_name, "Datastorage/FNN/FTLE/Trajectories/timesteps.hdf5")

        lstm_ftle_traj = os.path.join(self.base_path, experiment_name, "Datastorage/LSTM/FTLE/Trajectories/trajectories.hdf5")
        lstm_ftle_timesteps = os.path.join(self.base_path, experiment_name, "Datastorage/LSTM/FTLE/Trajectories/timesteps.hdf5")
        
        return ref_ftle_traj, ref_ftle_timesteps, woh_ftle_traj, woh_ftle_timesteps, fnn_ftle_traj, fnn_ftle_timesteps, lstm_ftle_traj, lstm_ftle_timesteps

    def get_test_paths_for_clustering(self, experiment_name): 
        ref_ftle_traj = os.path.join(self.base_path, experiment_name,"Datastorage/Reference/AutomatedTesting/TSpan1/trajectories.hdf5")
        ref_ftle_timesteps = os.path.join(self.base_path, experiment_name, "Datastorage/Reference/AutomatedTesting/TSpan1/timesteps.hdf5")

        woh_ftle_traj = os.path.join(self.base_path, experiment_name, "Datastorage/WOH/AutomatedTesting/TSpan1/solution.hdf5")
        woh_ftle_timesteps = os.path.join(self.base_path, experiment_name, "Datastorage/WOH/AutomatedTesting/TSpan1/timesteps.hdf5")

        fnn_ftle_traj = os.path.join(self.base_path, experiment_name, "Datastorage/FNN/AutomatedTesting/TSpan1/solution.hdf5")
        fnn_ftle_timesteps = os.path.join(self.base_path, experiment_name, "Datastorage/FNN/AutomatedTesting/TSpan1/timesteps.hdf5")

        lstm_ftle_traj = os.path.join(self.base_path, experiment_name,  "Datastorage/LSTM/AutomatedTesting/TSpan1/solution.hdf5")
        lstm_ftle_timesteps = os.path.join(self.base_path, experiment_name, "Datastorage/LSTM/AutomatedTesting/TSpan1/timesteps.hdf5")
        
        return ref_ftle_traj, ref_ftle_timesteps, woh_ftle_traj, woh_ftle_timesteps, fnn_ftle_traj, fnn_ftle_timesteps, lstm_ftle_traj, lstm_ftle_timesteps

    def get_basset_paths(self): 
        basset_ref_tspan_1 = os.path.join(self.base_path,"Reference/AutomatedTesting/TSpan1/trajectories_basset.hdf5")
        basset_fnn_tspan_1 = os.path.join(self.base_path,"FNN/AutomatedTesting/TSpan1/basset_values_integrated.hdf5")
        basset_lstm_tspan_1 = os.path.join(self.base_path,"LSTM/AutomatedTesting/TSpan1/basset_values_integrated.hdf5")
        
        return basset_ref_tspan_1, basset_fnn_tspan_1, basset_lstm_tspan_1

    def get_basset_timesteps(self): 
        basset_ref_timesteps_tspan_1 = os.path.join(self.base_path,"Reference/AutomatedTesting/TSpan1/timesteps_basset.hdf5")
        basset_fnn_timesteps_tspan_1 = os.path.join(self.base_path,"FNN/AutomatedTesting/TSpan1/basset_timesteps.hdf5")
        basset_lstm_timesteps_tspan_1 = os.path.join(self.base_path,"LSTM/AutomatedTesting/TSpan1/basset_timesteps.hdf5")
        
        return basset_ref_timesteps_tspan_1, basset_fnn_timesteps_tspan_1, basset_lstm_timesteps_tspan_1

    def get_basset_paths_extrapolation(self): 
        basset_ref_tspan_2 = os.path.join(self.base_path,"Reference/AutomatedTesting/TSpan2/trajectories_basset.hdf5")
        basset_fnn_tspan_2 = os.path.join(self.base_path,"FNN/AutomatedTesting/TSpan2/basset_values_integrated.hdf5")
        basset_lstm_tspan_2 = os.path.join(self.base_path,"LSTM/AutomatedTesting/TSpan2/basset_values_integrated.hdf5")
        
        return basset_ref_tspan_2, basset_fnn_tspan_2, basset_lstm_tspan_2

    def get_basset_timesteps_extrapolation(self): 
        basset_ref_timesteps_tspan_2 = os.path.join(self.base_path,"Reference/AutomatedTesting/TSpan2/timesteps_basset.hdf5")
        basset_fnn_timesteps_tspan_2 = os.path.join(self.base_path,"FNN/AutomatedTesting/TSpan2/basset_timesteps.hdf5")
        basset_lstm_timesteps_tspan_2 = os.path.join(self.base_path,"LSTM/AutomatedTesting/TSpan2/basset_timesteps.hdf5")
        
        return basset_ref_timesteps_tspan_2, basset_fnn_timesteps_tspan_2, basset_lstm_timesteps_tspan_2

    def get_basset_fig_paths(self,root_folder, experiment_name): 
        basset_fnn_tspan_1_fig = os.path.join(root_folder, f"Results/Figures/{experiment_name}_basset_fnn_tspan_1.png")
        basset_lstm_tspan_1_fig = os.path.join(root_folder, f"Results/Figures/{experiment_name}_basset_lstm_tspan_1.png")
        basset_comparison = os.path.join(root_folder, f"Results/Figures/{experiment_name}_basset_comparison.pdf")
        return basset_fnn_tspan_1_fig, basset_lstm_tspan_1_fig, basset_comparison

    def get_loss_paths(self, experiment_name): 
        fnn_adam_train = os.path.join(self.base_path, experiment_name, "Datastorage/FNN/Training/LossADAM.hdf5")
        fnn_adam_test = os.path.join(self.base_path, experiment_name, "Datastorage/FNN/Training/TestLossADAM.hdf5")
        fnn_bfgs_train = os.path.join(self.base_path, experiment_name, "Datastorage/FNN/Training/LossBFGS.hdf5")
        fnn_bfgs_test = os.path.join(self.base_path, experiment_name, "Datastorage/FNN/Training/TestLossBFGS.hdf5")

        lstm_adam_train = os.path.join(self.base_path, experiment_name, "Datastorage/LSTM/Training/LossADAM.hdf5")
        lstm_adam_test = os.path.join(self.base_path, experiment_name, "Datastorage/LSTM/Training/TestLossADAM.hdf5")
        lstm_bfgs_train = os.path.join(self.base_path, experiment_name, "Datastorage/LSTM/Training/LossBFGS.hdf5")
        lstm_bfgs_test = os.path.join(self.base_path, experiment_name, "Datastorage/LSTM/Training/TestLossBFGS.hdf5")
        return fnn_adam_train, fnn_adam_test, fnn_bfgs_train, fnn_bfgs_test, lstm_adam_train, lstm_adam_test, lstm_bfgs_train, lstm_bfgs_test
    
    
    def get_loss_fig_path(self, experiment_name): 
        return os.path.join(self.base_path, f"Results/Figures/{experiment_name}_losses.pdf")
    
    def get_path_error_over_time_fig_path(self, root, experiment_name):
        return os.path.join(root, f"Results/Figures/error_over_time.pdf")
    
    def get_loss_convergence_path(self): 
        last_losses = os.path.join(self.base_path, f"Results/Figures/loss_convergence.{self.figure_format}")
        average_distances = os.path.join(self.base_path, f"Results/Figures/average_distances.{self.figure_format}")
        return last_losses, average_distances

    def get_info_file_paths(self, root_folder = "",  experiment_name = ""): 
        if not root_folder: 
            root_folder = self.base_path
        info_file_path = os.path.join(root_folder, f"Results/{experiment_name}-evaluation.txt")
        return info_file_path

    def get_loss_info_file_paths(self, root_folder = "",  experiment_name = ""): 
        if not root_folder: 
            root_folder = self.base_path
        loss_info_file_path = os.path.join(root_folder, f"Results/{experiment_name}-loss_statistics.txt")
        loss_convergence_info_file_path = os.path.join(root_folder, f"Results/loss_convergence_statistics.txt")
        return loss_info_file_path, loss_convergence_info_file_path
    
    def get_info_file_paths_extrapolation(self, root_folder = "", experiment_name = ""): 
        if not root_folder: 
            root_folder = self.base_path
        info_file_path = os.path.join(root_folder, f"Results/{experiment_name}-evaluation_extrapolation.txt")
        return info_file_path
    
    def get_cluster_analysisinfo_file_paths(self, root_folder = ""): 
        if not root_folder: 
            root_folder = self.base_path
        info_file_path = os.path.join(root_folder, f"Results/cluster_evaluation.txt")
        return info_file_path

    def get_four_trajectories_path(self, experiment_name, root_folder = ""): 
        if not root_folder: 
            root_folder = self.base_path
        trajectories_2D_path = os.path.join(root_folder, f"Results/Figures/trajectories_{experiment_name}_2D.pdf")
        trajectories_3D_path = os.path.join(root_folder, f"Results/Figures/trajectories_{experiment_name}_3D.pdf")
        return trajectories_2D_path, trajectories_3D_path

    def get_fluid_field_figure_paths(self, field_name): 
        return os.path.join(self.base_path, f"Results/Figures/fluid_field_{field_name}.pdf")

    def get_four_trajectories_path_extrapolation(self, experiment_name, root_folder = ""): 
        if not root_folder: 
            root_folder = self.base_path
        trajectories_2D_path = os.path.join(root_folder, f"Results/Figures/trajectories_{experiment_name}_2D_extrapolation.pdf")
        trajectories_3D_path = os.path.join(root_folder, f"Results/Figures/trajectories_{experiment_name}_3D_extrapolation.pdf")
        return trajectories_2D_path, trajectories_3D_path

    def get_cluster_convergence_path(self, root_folder): 
        cluster_convergence_path = os.path.join(root_folder, f"Results/Figures/cluster_convergence.pdf") # Why not self.base_path?
        return cluster_convergence_path
    