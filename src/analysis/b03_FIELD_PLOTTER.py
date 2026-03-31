import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import MaxNLocator
import h5py

class FieldPlotter():
    def __init__(self, velocity_field): 
        plt.rcParams['font.family'] = 'serif'
        plt.rcParams["font.serif"] = ["STIXGeneral"]
        self.vel_field = velocity_field
        self.x_min = -1#-0.49#-1
        self.x_max = 1#0.53#1 
        self.nx = 16

        self.y_min = -1#-0.51#-1
        self.y_max = 1#0.51#1#2
        self.ny = 16

        self.z_min = -1#-0.018#- 1
        self.z_max =1# 1.766#1
        self.nz = 9

        self.grey_min = 0.5
        self.grey_max = 1.0
        self.fontsize = 28
        self.labelpad = 28
        self.tick_pad = 15

    
    # Should be a more or less valid solution but can be merged in one function
    # Here we set the params for the plot manually to save time
    # Maybe outsource it later 
    def plot_vortex_field(self, save_path, show_fig = False): 
        base = plt.cm.Greys
        self.x_min = -2.2
        self.x_max = 2.2
        self.nx = 15

        self.y_min = -2.2
        self.y_max = 2.2
        self.ny = 15

        self.z_min = -2.2
        self.z_max =2.2
        self.nz = 9
        x = np.linspace(self.x_min, self.x_max, self.nx)
        y = np.linspace(self.y_min, self.y_max, self.ny)
        z = np.linspace(self.z_min, self.z_max, self.nz)
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

        U = np.zeros_like(X)
        V = np.zeros_like(Y)
        W = np.zeros_like(Z)

        # Iteration über alle Gitterpunkte
        for idx in np.ndindex(X.shape):
            xi, yi, zi = X[idx], Y[idx], Z[idx]
            U[idx], V[idx], W[idx] = self.vel_field.get_velocity(xi, yi, zi, t=0.0)

        speed = np.sqrt(U**2 + V**2 + W**2)

        step = (slice(None, None, 2),
        slice(None, None, 2),
        slice(None, None, 2))

        X_s, Y_s, Z_s = X[step], Y[step], Z[step]
        U_s, V_s, W_s = U[step], V[step], W[step]
        S_s = speed[step]

        Xf, Yf, Zf = X_s.ravel(), Y_s.ravel(), Z_s.ravel()
        Uf, Vf, Wf = U_s.ravel(), V_s.ravel(), W_s.ravel()
        Sf = S_s.ravel()

        norm = plt.Normalize(Sf.min(), Sf.max())

        cmap = mcolors.LinearSegmentedColormap.from_list("Greys_cut", base(np.linspace(self.grey_min, self.grey_max, 256)))

        colors = cmap(norm(Sf)) 
        
        fig = plt.figure(figsize=(9, 9))
        ax = fig.add_subplot(111, projection="3d")

        ax.quiver(
            Xf, Yf, Zf,
            Uf, Vf, Wf,
            length=0.15, normalize=False, pivot="tail", arrow_length_ratio = 0.4,
            colors=colors)


        ax.set_xlabel("x", fontsize = self.fontsize,  labelpad=self.labelpad)
        ax.set_ylabel("y", fontsize = self.fontsize,  labelpad=self.labelpad)
        ax.set_zlabel("z", fontsize = self.fontsize,  labelpad=self.labelpad)

        ax.tick_params(axis='x', pad=self.tick_pad)
        ax.tick_params(axis='y', pad=self.tick_pad)
        ax.tick_params(axis='z', pad=self.tick_pad)

        ax.set_box_aspect([1, 1, 1])

        ax.xaxis.set_major_locator(MaxNLocator(5))  
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.zaxis.set_major_locator(MaxNLocator(5))
        plt.tick_params(axis='both', labelsize=self.fontsize)
        plt.tight_layout()
        fig.subplots_adjust(left=-0.0, right=0.99, bottom=0.1, top=0.99)

        plt.savefig(save_path, format='pdf', dpi=200)
        if show_fig: 
            plt.show()
        plt.close(fig)

    def plot_interpolated_field(self, save_path, show_fig = False): 
        base = plt.cm.Greys
        self.x_min = -0.49
        self.x_max = 0.53
        self.nx = 9
        slice_val = 1

        self.y_min = -0.51
        self.y_max = 0.51
        self.ny = 9

        self.z_min = -0.018
        self.z_max = 1.766
        self.nz = 9#9
        x = np.linspace(self.x_min, self.x_max, self.nx)
        y = np.linspace(self.y_min, self.y_max, self.ny)
        z = np.linspace(self.z_min, self.z_max, self.nz)
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

        U = np.zeros_like(X)
        V = np.zeros_like(Y)
        W = np.zeros_like(Z)

        for idx in np.ndindex(X.shape):
            xi, yi, zi = X[idx], Y[idx], Z[idx]
            U[idx], V[idx], W[idx] = self.vel_field.get_velocity(xi, yi, zi, t=0.0)

        speed = np.sqrt(U**2 + V**2 + W**2)

        step = (slice(None, None, slice_val),
        slice(None, None, slice_val),
        slice(None, None, slice_val))

        X_s, Y_s, Z_s = X[step], Y[step], Z[step]
        U_s, V_s, W_s = U[step], V[step], W[step]
        S_s = speed[step]

        Xf, Yf, Zf = X_s.ravel(), Y_s.ravel(), Z_s.ravel()
        Uf, Vf, Wf = U_s.ravel(), V_s.ravel(), W_s.ravel()
        Sf = S_s.ravel()

        norm = plt.Normalize(Sf.min(), Sf.max())   
        cmap = mcolors.LinearSegmentedColormap.from_list("Greys_cut", base(np.linspace(self.grey_min, self.grey_max, 256)))
        colors = cmap(norm(Sf))   
        
        fig = plt.figure(figsize=(9, 9))
        ax = fig.add_subplot(111, projection="3d")

        ax.quiver(
            Xf, Yf, Zf,
            Uf, Vf, Wf,
            length=0.4, normalize=False, pivot="tail", arrow_length_ratio = 0.4,
            colors=colors)

        ax.set_xlabel("x", fontsize = self.fontsize,  labelpad=self.labelpad)
        ax.set_ylabel("y", fontsize = self.fontsize,  labelpad=self.labelpad)
        ax.set_zlabel("z", fontsize = self.fontsize,  labelpad=self.labelpad)

        ax.tick_params(axis='x', pad=self.tick_pad)
        ax.tick_params(axis='y', pad=self.tick_pad)
        ax.tick_params(axis='z', pad=self.tick_pad)

        ax.set_box_aspect([1, 1, 1])

        ax.xaxis.set_major_locator(MaxNLocator(5))  
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.zaxis.set_major_locator(MaxNLocator(5))
        plt.tick_params(axis='both', labelsize=self.fontsize)
        plt.tight_layout()
        fig.subplots_adjust(left=-0.0, right=0.99, bottom=0.1, top=0.99)

        plt.savefig(save_path, format='pdf', dpi=200)
        if show_fig: 
            plt.show()
        plt.close(fig)
        
