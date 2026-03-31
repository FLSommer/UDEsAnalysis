import numpy as np
import h5py

class ErrorCalc(): 
    def calc_error_keys(self, keys, path_ude_pred, path_reference_sol): 
        position_file_ude = h5py.File(path_ude_pred, "r")
        position_file_reference = h5py.File(path_reference_sol, "r")
        if not(keys):
            length = len(position_file_ude.keys())
            keys = list(range(1,length)) # one key stores parameters
            keys.sort()     
        all_distances = []
        for key in keys:         
            x_vals_reference = np.array(position_file_reference[str(key)], copy=None)[:,0]
            y_vals_reference = np.array(position_file_reference[str(key)], copy=None)[:,1]
            z_vals_reference = np.array(position_file_reference[str(key)], copy=None)[:,2]
            x_vals = np.array(position_file_ude[str(key)], copy=None)[:,0]
            y_vals = np.array(position_file_ude[str(key)], copy=None)[:,1]
            z_vals = np.array(position_file_ude[str(key)], copy=None)[:,2]
            all_distances.append(self.calc_relative_euclidian_distance(x_vals_reference, y_vals_reference, z_vals_reference, x_vals, y_vals, z_vals))
        position_file_ude.close()
        position_file_reference.close()  
        return all_distances

    def calc_relative_euclidian_distance(self, x_vals_reference, y_vals_reference, z_vals_reference, x_vals, y_vals, z_vals): 
        distances = []
        max_l2 = self.calc_max_euclidean_distance(x_vals_reference, y_vals_reference, z_vals_reference)
        for time_step in range(len(x_vals_reference)): 
            xd = x_vals_reference[time_step] - x_vals[time_step]
            yd = y_vals_reference[time_step] - y_vals[time_step]
            zd = z_vals_reference[time_step] - z_vals[time_step]
            norm = -1.0 if max_l2 == 0 else np.sqrt(xd ** 2 + yd ** 2 + zd ** 2)/max_l2
            distances.append(norm)
        return distances

    # Similar to the method above, but here we  don't use the maximum eucl. distance as norm
    def calc_error_over_time(self, keys, path_ude_pred, path_reference_sol): 
        def calc_relative_distance(x_vals_reference, y_vals_reference, z_vals_reference, x_vals, y_vals, z_vals): 
            distances = []
            for time_step in range(len(x_vals_reference)): 
                max_l2 = self.calc_max_euclidean_distance(x_vals_reference[:time_step+1], y_vals_reference[:time_step+1], z_vals_reference[:time_step+1])
                xd = x_vals_reference[time_step] - x_vals[time_step]
                yd = y_vals_reference[time_step] - y_vals[time_step]
                zd = z_vals_reference[time_step] - z_vals[time_step]
                norm = -1.0 if max_l2 == 0 else np.sqrt(xd ** 2 + yd ** 2 + zd ** 2)/max_l2
                distances.append(norm)
            return distances

        position_file_ude = h5py.File(path_ude_pred, "r")
        position_file_reference = h5py.File(path_reference_sol, "r")
        if not(keys):
            length = len(position_file_ude.keys())
            keys = list(range(1,length)) # one key stores parameters
            keys.sort()     
        all_distances = []
        for key in keys:         
            x_vals_reference = np.array(position_file_reference[str(key)], copy=None)[:,0]
            y_vals_reference = np.array(position_file_reference[str(key)], copy=None)[:,1]
            z_vals_reference = np.array(position_file_reference[str(key)], copy=None)[:,2]
            x_vals = np.array(position_file_ude[str(key)], copy=None)[:,0]
            y_vals = np.array(position_file_ude[str(key)], copy=None)[:,1]
            z_vals = np.array(position_file_ude[str(key)], copy=None)[:,2]
            all_distances.append(calc_relative_distance(x_vals_reference, y_vals_reference, z_vals_reference, x_vals, y_vals, z_vals))
        position_file_ude.close()
        position_file_reference.close()  
        return all_distances


    
    def calc_max_euclidean_distance(self, x_vals, y_vals, z_vals): 
        distances = [np.sqrt(x ** 2 + y ** 2 + z ** 2) for x,y,z in zip(x_vals, y_vals, z_vals)]
        return np.max(distances)

    def calc_max_with_particle_number(self, distance_vector):
        max_dist = 0.0
        max_particle_number = ""
        for index, trajectory_dist in enumerate(distance_vector): 
            if np.max(trajectory_dist[1:]) > max_dist: 
                max_dist = np.max(trajectory_dist[1:])
                max_particle_number = str(index+1)
        return max_dist, max_particle_number
        
    def calc_min_with_particle_number(self, distance_vector):
        min_dist = distance_vector[0][1]
        print(min_dist)
        min_particle_number = ""
        for index, trajectory_dist in enumerate(distance_vector): 
            if np.min(trajectory_dist[1:]) <= min_dist: 
                min_dist = np.min(trajectory_dist[1:])
                min_particle_number = str(index+1)
        return min_dist, min_particle_number
    
    def calc_max_distances(self, distances): 
        return [np.max(distance_vector) for distance_vector in distances]

    def find_best_trajectory(self, distances):
        max_distances = self.calc_max_distances(distances)
        min_dist = max_distances[0]
        min_particle_number = "1"
        for index, trajectory_dist in enumerate(max_distances): 
            if max_distances[index] <= min_dist: 
                min_dist = max_distances[index]
                min_particle_number = str(index+1)
        return min_dist, min_particle_number
    
    def find_worst_trajectory(self, distances):
        max_distances = self.calc_max_distances(distances)
        max_dist = -2.0
        max_particle_number = "-1"
        for index, trajectory_dist in enumerate(max_distances): 
            if max_distances[index] >= max_dist: 
                max_dist = max_distances[index]
                max_particle_number = str(index+1)
        return max_dist, max_particle_number
    
    def calc_average_max_pointwise_distances(self, distances): 
        max_distances = self.calc_max_distances(distances)
        return np.mean(max_distances)
    
    # Gets all distances of one trajectories and returns min, max and average rel. distance of this 
    def analyse_one_trajectory(self, key, distances): 
        trajectory = distances[int(key)-1]
        return np.min(trajectory), np.max(trajectory), np.mean(trajectory)

    #############################################################################
    #                                                                           #            
    #      Main Method. Called to analyse an experiment.                        #
    #      Params:                                                              #
    #      1) Path to solution files (reference and ude)                        #
    #      2) Path to info file                                                 #
    #      3) Title (for info file to specify experiment)                       #   
    #      4) Open Mode for Info file:                                          #     
    #                                                                           #                                
    #############################################################################
    def error_calc_routine_1(self, path_ude_pred, path_reference_sol, path_to_info_file, title="Results", open_mode="a", write_output = False): 
        distances = self.calc_error_keys("",path_ude_pred, path_reference_sol)
        (max_dist, max_particle_number) = self.find_worst_trajectory(distances)
        (min_dist, min_particle_number) = self.find_best_trajectory(distances)
        best_min, best_max, best_avg = self.analyse_one_trajectory(min_particle_number, distances)
        worst_min, worst_max, worst_avg = self.analyse_one_trajectory(max_particle_number, distances)
        
        average_distance = self.calc_average_max_pointwise_distances(distances)
        if write_output: 
            with open(path_to_info_file, open_mode) as f: 
                f.write("###########################################\n")
                f.write(f"##                {title}               ##\n")
                f.write("###########################################\n\n")
                f.write(f"Minimum max. rel. euclidean distance: {min_dist}\n\n")
                f.write(f"Number of best trajectory: {min_particle_number}\n\n")
                f.write(f"Maximum max. rel. euclidean distance:: {max_dist}\n\n")
                f.write(f"Number of worst trajectory: {max_particle_number}\n\n")
                f.write(f"Average-Distance: {average_distance}\n\n")
                f.write("##                Best trajcetory              ##\n")
                f.write(f"Minimum rel. euclidean distance: {best_min}\n\n")
                f.write(f"Maximum rel. euclidean distance: {best_max}\n\n")
                f.write(f"Average rel. euclidean distance: {best_avg}\n\n")
                f.write("##                Worst trajcetory              ##\n")
                f.write(f"Minimum rel. euclidean distance: {worst_min}\n\n")
                f.write(f"Maximum rel. euclidean distance: {worst_max}\n\n")
                f.write(f"Average rel. euclidean distance: {worst_avg}\n\n")    
        return average_distance, min_dist, min_particle_number, max_dist, max_particle_number
    
    def append_comparison_distance(self, path_ude_pred, path_comparison_ude, path_reference_sol, key, path_to_info_file, model_name="missing", open_mode="a"):
        distances_ude = self.calc_error_keys([key], path_ude_pred, path_reference_sol)
        avg_distance_ude = np.mean(distances_ude)
        distances_comparison = self.calc_error_keys([key], path_comparison_ude, path_reference_sol)
        avg_distance_comparison = np.mean(distances_comparison)
        with open(path_to_info_file, open_mode) as f: 
            f.write("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n")
            f.write(f"~~          {model_name} Comparison      +\n")
            f.write("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n")
            f.write(f"Average-Distance of {model_name}: {avg_distance_ude}\n\n")
            f.write(f"Average-Distance of other model one same trajectory: {avg_distance_comparison}\n\n")
