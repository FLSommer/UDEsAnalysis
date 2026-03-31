import numpy as np

class vortex_field_3d_omega_tz:
    def __init__(self):
        self.limits = False
        self.periodic = False
        self.alpha = 0.2
        self.omega_0 = 1

    def omega_z(self, z, t):
        return self.omega_0 + self.alpha * (np.sin(z) ** 2) * (np.cos(t) ** 2)
    
    def omega_prime_z(self, z, t):
        return 2 * self.alpha * np.sin(z) * np.cos(z) * (np.cos(t) ** 2)
    
    def omega_prime_t(self, z, t):
        return -2 * self.alpha * (np.sin(z) ** 2) * np.sin(t) * np.cos(t) 

    def get_velocity(self, x, y, z, t):
        u1 = -y * self.omega_z(z, t)
        u2 = x * self.omega_z(z, t)
        u3 = 0.0
        return u1, u2, u3

    def get_gradient(self, x, y, z, t):
        u1x = 0.0
        u1y = -1.0 * self.omega_z(z, t)
        u1z = -y * self.omega_prime_z(z, t)
        u2x = 1.0 * self.omega_z(z, t)
        u2y = 0.0
        u2z = x * self.omega_prime_z(z, t)
        u3x = 0.0
        u3y = 0.0
        u3z = 0.0
        return u1x, u1y, u1z, u2x, u2y, u2z, u3x, u3y, u3z

    def get_dudt(self, x, y, z, t):
        u1t = -y * self.omega_prime_t(z, t)
        u2t = x * self.omega_prime_t(z, t)
        u3t = 0.0
        return u1t, u2t, u3t

class vortex_field_3d_omega_tz_nondim:
    def __init__(self, params):
        self.char_vel = params["characteristicVelocity"]
        self.char_time = params["timeScale"]
        self.char_length = self.char_vel * self.char_time
        self.alpha = 0.2
        self.omega_0 = 1

    def omega_z(self, z, t):
        return self.omega_0 + self.alpha * (np.sin(z) ** 2) * (np.cos(t) ** 2)
    
    def omega_prime_z(self, z, t):
        return 2 * self.alpha * np.sin(z) * np.cos(z) * (np.cos(t) ** 2)
    
    def omega_prime_t(self, z, t):
        return -2 * self.alpha * (np.sin(z) ** 2) * np.sin(t) * np.cos(t) 

    def get_velocity(self, x, y, z, t):
        u1 = -y * self.char_length * self.omega_z(z * self.char_length, t * self.char_time)
        u2 = x * self.char_length * self.omega_z(z * self.char_length, t * self.char_time)
        u3 = 0.0
        return u1 / self.char_vel, u2 / self.char_vel, u3 / self.char_vel

    def get_gradient(self, x, y, z, t):
        nondim_factor = (self.char_length / self.char_vel)
        u1x = 0.0 * nondim_factor
        u1y = -1.0 * self.omega_z(z * self.char_length, t * self.char_time) * nondim_factor
        u1z = -y * self.char_length * self.omega_prime_z(z * self.char_length, t * self.char_time) * nondim_factor
        u2x = 1.0  * self.omega_z(z * self.char_length, t * self.char_time) * nondim_factor
        u2y = 0.0 * nondim_factor
        u2z = x * self.char_length * self.omega_prime_z(z * self.char_length, t * self.char_time) * nondim_factor
        u3x = 0.0 * nondim_factor
        u3y = 0.0 * nondim_factor
        u3z = 0.0 * nondim_factor
        return u1x, u1y, u1z, u2x, u2y, u2z, u3x, u3y, u3z

    def get_dudt(self, x, y, z, t):
        nondim_factor = (self.char_time / self.char_vel)
        u1t = -y * self.char_length * self.omega_prime_t(z * self.char_length, t * self.char_time) * nondim_factor
        u2t = x * self.char_length * self.omega_prime_t(z * self.char_length, t * self.char_time) * nondim_factor
        u3t = 0.0
        return u1t, u2t, u3t
    
