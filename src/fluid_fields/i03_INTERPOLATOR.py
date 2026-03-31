import numpy as np
from findiff import Diff
import os
import pickle
           
"""
Class for loading and evaluating interpolation objects. 
"""

class Interpolator():
    # MARK: Constructor Iterpolator 
    def __init__(self, iterpolator_obj_dir): 
        self.pos_eps = 0.0001
        # Must be odd
        self.grad_calc_steps = 9
        self.gradient_interval_ratio = 100

        self.iterpolator_obj_dir = iterpolator_obj_dir

        self.t_vals_path = os.path.join(self.iterpolator_obj_dir , "t_vals.npy")
        self.pos_boundaries_path = (os.path.join(self.iterpolator_obj_dir, "pos_boundaries.npy"))

        with open(self.pos_boundaries_path, "rb") as boundaries_file: 
            self.boundaries = np.load(boundaries_file)

        # Make sure, that code doesn't try to perform "extrapolation" by inaccuracy: Move boundaries
        (self.x_min, self.x_max) = (self.boundaries[0, 0] + self.pos_eps, self.boundaries[0, 1] - self.pos_eps)
        (self.y_min, self.y_max) = (self.boundaries[1, 0] + self.pos_eps, self.boundaries[1, 1] - self.pos_eps)
        (self.z_min, self.z_max) = (self.boundaries[2, 0] + self.pos_eps, self.boundaries[2, 1] - self.pos_eps)

        with open(self.t_vals_path, "rb") as t_file: 
            self.t = np.load(t_file)
        self.start_t = self.t[0]
        self.end_t = self.t[-1]
        self.delta_t = (self.end_t - self.start_t)/(len(self.t) - 1)
        self.interpolators = [self.load_interpolators_3d(time_index) for time_index in range(len(self.t))]


    def load_interpolators_3d(self, index_t = 0): 
        path_timestep =  os.path.join(self.iterpolator_obj_dir, "t_index="+str(index_t))
        
        with open(os.path.join(path_timestep, "interpolator"), "rb") as interp_file: 
            interpolator = pickle.load(interp_file)

        return interpolator
    
    def get_interpolators(self):
        return self.interpolators 
    
    def get_index_t(self, t_val):
        return np.clip([int(round((t_val - self.start_t) / self.delta_t))], 0, len(self.t) - 1)[0]

    #MARK: Time derivative
    def get_dudt(self, x, y, z, t):
        t_1 = self.get_index_t(t)

        if t_1 == len(self.t) - 1 or (t < self.t[t_1] and t_1 != 0): 
            t_1 -= 1
        t_2 = t_1 + 1

        delta_t = self.t[t_2] - self.t[t_1]

        u_1,v_1,w_1 = self.get_velocity(x, y, z, self.t[t_1])
        u_2,v_2,w_2 = self.get_velocity(x, y, z, self.t[t_2])
        
        return (u_2 - u_1)/delta_t, (v_2 - v_1)/delta_t, (w_2 - w_1)/delta_t, 


    # Pos Environments
    def get_pos_env(self, pos, pos_min, pos_max): 
        max_interval_len_grad = (pos_max - pos_min) / self.gradient_interval_ratio
        max_stepwidth = max_interval_len_grad / self.grad_calc_steps
        
        if pos <= pos_min:
            x_vals = [pos_min + i * max_stepwidth for i in range(self.grad_calc_steps)] 
            index = 0
        elif pos >= pos_max:
            env_start = pos_max - max_stepwidth * (self.grad_calc_steps - 1)
            x_vals = [env_start + i * max_stepwidth for i in range(self.grad_calc_steps)]
            # Not possible to extrapolate here: Make sure that last element is not greater (but equal) then the interval end
            x_vals[-1] = pos_max 
            index = (self.grad_calc_steps - 1)
        else: 
            boundary_dist = np.min([np.abs(pos - pos_max), np.abs(pos - pos_min), max_interval_len_grad/2])
            boundary_left = pos - boundary_dist
            stepwidth = (2 * boundary_dist)/(self.grad_calc_steps - 1)
            x_vals = [boundary_left + i * stepwidth for i in range(self.grad_calc_steps)]
            index = int((self.grad_calc_steps - 1)/2)

        return x_vals, index

    # MARK: Gradient
    def get_gradient(self, x, y, z, t):         
        x_env, x_index = self.get_pos_env(x, self.x_min, self.x_max)
        vel_dx = np.array([self.get_velocity(x_in, y, z, t) for x_in in x_env])

        y_env, y_index = self.get_pos_env(y, self.y_min, self.y_max)
        vel_dy = np.array([self.get_velocity(x, y_in, z, t) for y_in in y_env])

        z_env, z_index = self.get_pos_env(z, self.z_min, self.z_max)
        vel_dz = np.array([self.get_velocity(x, y, z_in, t) for z_in in z_env])

        # u-vals : _[:,0], v-vals: _[:,1], w-vals: _[:,2] 
        d_dx = Diff(0, np.abs(x_env[1] - x_env[0]))  
        du_dx = d_dx(vel_dx[:,0])[x_index]
        dv_dx = d_dx(vel_dx[:,1])[x_index]
        dw_dx = d_dx(vel_dx[:,2])[x_index]

        d_dy = Diff(0, np.abs(y_env[1] - y_env[0]))  
        du_dy = d_dy(vel_dy[:,0])[y_index]
        dv_dy = d_dy(vel_dy[:,1])[y_index]
        dw_dy = d_dy(vel_dy[:,2])[y_index]

        d_dz= Diff(0, np.abs(z_env[1] - z_env[0]))  
        du_dz = d_dz(vel_dz[:,0])[z_index]
        dv_dz = d_dz(vel_dz[:,1])[z_index]
        dw_dz = d_dz(vel_dz[:,2])[z_index]

        return du_dx, du_dy, du_dz, dv_dx, dv_dy, dv_dz, dw_dx, dw_dy, dw_dz
    
    # MARK: Velocity
    def get_velocity(self, x, y, z, t): 
        t_1 = self.get_index_t(t)
        
        # Ensure t_2 > t_1
        if t_1 == len(self.t) - 1 or (t < self.t[t_1] and t_1 != 0): 
            t_1 -= 1
        t_2 = t_1 + 1

        interpolator_t_1 = self.interpolators[t_1]
        interpolator_t_2 = self.interpolators[t_2]
        
        [u_1, v_1, w_1] = interpolator_t_1([x,y,z])[0]
        [u_2, v_2, w_2] = interpolator_t_2([x,y,z])[0]

        u_inter = u_1 + ((u_2 - u_1)/(self.t[t_2] - self.t[t_1])) * (t - self.t[t_1])
        v_inter = v_1 + ((v_2 - v_1)/(self.t[t_2] - self.t[t_1])) * (t - self.t[t_1])
        w_inter = w_1 + ((w_2 - w_1)/(self.t[t_2] - self.t[t_1])) * (t - self.t[t_1])

        return u_inter, v_inter, w_inter 
    
def get_interpolator(iterpolator_obj_dir): 
    return Interpolator(iterpolator_obj_dir)

