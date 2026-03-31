import numpy as np
import matplotlib.pyplot as plt
import h5py

from analysis.a00_SHARED_VARIABLE import MPL_PARAMS_BASSET_2D_STACKED, MPL_PARAMS_BASSET_2D_STACKED_REF

def plot_double_basset_distribution_comparison_stacked(path_list_traj, path_timesteps, key, legend=[], save_path = "", show_plot = False):
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams["font.serif"] = ["STIXGeneral"]
    axis_labels = [r"$H^{(1)}$", r"$H^{(2)}$", r"$H^{(3)}$"]

    if len(path_list_traj) == 3: 
        mpl_params = MPL_PARAMS_BASSET_2D_STACKED_REF
    else: 
        mpl_params = MPL_PARAMS_BASSET_2D_STACKED

    fig_width = mpl_params["figure.figsize"][0]
    fig_height = mpl_params["figure.figsize"][1]
    fontsize = mpl_params["font.size"]
    markers =  mpl_params["markers"]
    markersize =  mpl_params["markersize"]
    linestyles =  mpl_params["linestyles"]
    colors = mpl_params["colors"]
    
    fig, axes = plt.subplots(3, 1, layout='tight', sharex = True)
    fig.set_figwidth(fig_width)
    fig.set_figheight(fig_height)

    if not legend:
        labels = [str(i+1) for i, _ in enumerate(path_list_traj)]
    else:
        labels = legend

    with h5py.File(path_timesteps, "r") as t_file: 
        t = t_file["timesteps"][:] 
    
    index = 0
    for path, color, style, marker in zip(path_list_traj, colors, linestyles, markers): 
        with h5py.File(path, "r") as file: 
            # New file structure: 
            x = file[str(key)][:,6] 
            y = file[str(key)][:,7] 
            z = file[str(key)][:,8] 

        markers_on = np.arange(1, len(t), int((len(t))/20))
        axes[0].plot(t, x, linewidth = "2", linestyle = style, marker=marker, markersize=markersize,  markevery=markers_on,  color=color, label=labels[index])
        axes[0].set_ylabel(axis_labels[0], fontsize=fontsize, labelpad=0.3)
        axes[0].tick_params("y", labelsize=fontsize)

        axes[1].plot(t, y, linewidth = "2", linestyle = style, marker=marker, markersize=markersize, markevery=markers_on,  color=color)
        axes[1].set_ylabel(axis_labels[1], fontsize=fontsize, labelpad=0.3)
        axes[1].tick_params("y", labelsize=fontsize)

        axes[2].plot(t, z, linewidth = "2", linestyle = style, marker=marker, markersize=markersize, markevery=markers_on,  color=color)
        axes[2].set_ylabel(axis_labels[2], fontsize=fontsize, labelpad=0.3)
        axes[2].tick_params("y", labelsize=fontsize)

        index += 1

    # --- Erster Datensatz ---
    fig.align_ylabels(axes)
    
    plt.xlabel('t', fontsize=fontsize, labelpad=0.3)
    plt.tick_params(axis='both', labelsize=fontsize)

    if legend:
        handles, labels_leg = axes[0].get_legend_handles_labels()

        fig.legend(
            handles, labels_leg,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.08),   
            ncol=len(labels_leg),         
            frameon=True,
            prop={'size': fontsize-4},
            columnspacing=1.0,
            handletextpad=0.5
        )
        fig.subplots_adjust(top=0.85)
    

    if save_path: 
        plt.savefig(save_path, format='pdf', dpi=200, bbox_inches='tight')
    if show_plot: 
        plt.show()
    plt.close(fig)
