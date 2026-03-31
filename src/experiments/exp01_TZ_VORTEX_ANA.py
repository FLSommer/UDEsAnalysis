import json
import os

from analysis.a01_ANALYSER_MAIN import Analyser_main
from fluid_fields.f01_OMEGA_TZ_VORTEX import vortex_field_3d_omega_tz_nondim
from utils.u01_PATH_GENERATOR import PathGenerator
from utils.u02_TRAJ_SPLITTER import split_testdata_into_timespans


class TZVortexExp(): 
    def __init__(self, main_path_analysis, json_path, json_path_ude, experiment_names_analysis, traj_numbers):
        self.traj_numbers = traj_numbers
        self.json_path = json_path
        self.json_path_ude = json_path_ude
        self.exp_series_root_folder = main_path_analysis
        self.params = self.get_params_json(self.json_path) 
        self.ude_params = self.get_params_json(self.json_path_ude) 
        self.exp_series_names = experiment_names_analysis
        self.fluid_field = vortex_field_3d_omega_tz_nondim(self.params)
        self.analyser = Analyser_main(self.exp_series_root_folder, self.exp_series_names)
        self.reference_trainin_path = os.path.join(main_path_analysis, f"{experiment_names_analysis[0]}/Datastorage/Reference/Training/trajectories.hdf5")

    def get_params_json(self, path):
        print("Reading in json data from the following path: ", path)
        with open(path) as json_file: 
            json_params = json.load(json_file)
        return json_params
    
    def split_all_test_data(self): 
        """
        Split test trajectories into training-length segments for all experiments.

        Notes
        -----
        - Iterates over all experiments in `self.exp_series_names`.
        - Applies splitting to FNN, LSTM, and WOH trajectories.
        - Uses `split_testdata_into_timespans` for each model.
        """
        for experiment_name in self.exp_series_names: 
            base_path = os.path.join(self.exp_series_root_folder, experiment_name, "Datastorage")
            path_generator = PathGenerator(base_path)
            _, fnn_train_timesteps, _ ,_, fnn_tspan1, fnn_tspan1_timesteps, fnn_tspan2, _ = path_generator.get_fnn_paths()
            _, lstm_train_timesteps, _, _, lstm_tspan1, lstm_tspan1_timesteps, lstm_tspan2, _ = path_generator.get_lstm_paths()
            _, woh_train_timesteps, _, _,  woh_tspan1, woh_tspan1_timesteps,  woh_tspan2, _ = path_generator.get_woh_paths()
            _, ref_train_timesteps, _, _, ref_tspan1, ref_tspan1_timesteps, ref_tspan2, _ = path_generator.get_ref_paths()

            basset_ref_tspan_1, basset_fnn_tspan_1, basset_lstm_tspan_1 = path_generator.get_basset_paths()
            basset_ref_tspan_2, basset_fnn_tspan_2, basset_lstm_tspan_2 = path_generator.get_basset_paths_extrapolation()
            basset_ref_timesteps_tspan_1, basset_fnn_timesteps_tspan_1, basset_lstm_timesteps_tspan_1 = path_generator.get_basset_timesteps()
        
            split_testdata_into_timespans(fnn_train_timesteps, fnn_tspan2, fnn_tspan1_timesteps, fnn_tspan1)
            split_testdata_into_timespans(lstm_train_timesteps, lstm_tspan2, lstm_tspan1_timesteps, lstm_tspan1)
            split_testdata_into_timespans(woh_train_timesteps, woh_tspan2, woh_tspan1_timesteps, woh_tspan1)
            split_testdata_into_timespans(ref_train_timesteps, ref_tspan2, ref_tspan1_timesteps, ref_tspan1)
            
            # Basset
            split_testdata_into_timespans(fnn_train_timesteps, basset_fnn_tspan_2, basset_fnn_timesteps_tspan_1, basset_fnn_tspan_1)
            split_testdata_into_timespans(lstm_train_timesteps, basset_lstm_tspan_2, basset_lstm_timesteps_tspan_1, basset_lstm_tspan_1)
            # Not really needed. This is already done in generation
            # split_testdata_into_timespans(ref_train_timesteps, basset_ref_tspan_2, basset_ref_timesteps_tspan_1, basset_ref_tspan_1) 



    def plot_fluid_field(self):
        self.analyser.analyse_fluid_field(vel_field=self.fluid_field, field_name = "Vortex")

    def run_complete_analysis(self, split_all_test_data = False): 
        if split_all_test_data: 
            self.split_all_test_data()



        # 1. Plot loss curve and convergence of final losses
        self.analyser.analyse_all_losses(epochs_adam = self.ude_params["NumberEpochsAdam"], epochs_bfgs = self.ude_params["MaxIterationsBFGS"]) 
        self.analyser.analyse_convergence(self.traj_numbers)

        # 2. Analyze rel. distances to the reference solution (for both timvespans and train sets)
        self.analyser.analyse_trajectories() # 
        self.analyser.analyse_trajectories_extrapolation() # Default: experiment_index = -1 => Maximum number of trajectories (100)
        
        self.analyser.analyse_trajectories(experiment_index=0)
        self.analyser.analyse_trajectories_extrapolation(experiment_index=0) # 1 Trajectory

        self.analyser.analyse_trajectories(experiment_index=1)
        self.analyser.analyse_trajectories_extrapolation(experiment_index=1) # 5 Trajectories

        self.analyser.analyse_trajectories(experiment_index=2)
        self.analyser.analyse_trajectories_extrapolation(experiment_index=2) # 10 Trajectories
        
        # 3 Error over time plot
        self.analyser.analyse_error_over_time()

        # 4 Clustering of final positions
        self.analyser.analyse_final_position_clustering(experiment_subset = [self.exp_series_names[-1]])
        
        #5 Plot (integrated) basset term
        self.analyser.analyse_basset_distribution()
         

        
        
        
        
         
        
    

        

        
