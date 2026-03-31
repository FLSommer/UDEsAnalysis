import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import h5py

from analysis.a00_SHARED_VARIABLE import MPL_PARAMS_RECT_PDF_FOUR_TRAJECTORIES_WALLS, MPL_PARAMS_TRAJECTORIES_2D, MPL_PARAMS_TRAJECTORIES_2D_WOH

def comparison_coordinate_splitted_stacked(path_list_traj, path_timesteps, key, legend=[], save_path = "", show_plot = False):
    if len(path_list_traj) == 3: 
        mpl_params = MPL_PARAMS_TRAJECTORIES_2D
    else: 
        mpl_params = MPL_PARAMS_TRAJECTORIES_2D_WOH

    fig_width = mpl_params["figure.figsize"][0]
    fig_height = mpl_params["figure.figsize"][1]
    fontsize = mpl_params["font.size"]
    markers =  mpl_params["markers"]
    linestyles =  mpl_params["linestyles"]
    colors = mpl_params["colors"]
    markersize = mpl_params["markersize"]

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams["font.serif"] = ["STIXGeneral"]

    fig, axes = plt.subplots(3, 1, layout='tight', sharex = True)
    fig.set_figwidth(fig_width)
    fig.set_figheight(fig_height)


    with h5py.File(path_timesteps, "r") as t_file: 
        t = t_file["timesteps"][:] 
    
    if not legend:
        labels = [str(i+1) for i, _ in enumerate(path_list_traj)]
    else:
        labels = legend

    index = 0
    for path, color, style, marker in zip(path_list_traj, colors, linestyles, markers): 
        
        with h5py.File(path, "r") as file: 
            x = file[str(key)][:,0] 
            y = file[str(key)][:,1] 
            z = file[str(key)][:,2] 
        
        markers_on = np.arange(1, len(t), int((len(t))/20))
        axes[0].plot(t, x, linewidth = "2", linestyle = style, marker=marker, markersize = markersize, markevery=markers_on,  color=color, label=labels[index])
        axes[0].set_ylabel("x", fontsize=fontsize, labelpad=0.3)
        axes[0].tick_params("y", labelsize=fontsize)

        axes[1].plot(t, y, linewidth = "2", linestyle = style, marker=marker, markersize = markersize, markevery=markers_on,  color=color)
        axes[1].set_ylabel("y", fontsize=fontsize, labelpad=0.3)
        axes[1].tick_params("y", labelsize=fontsize)

        axes[2].plot(t, z, linewidth = "2", linestyle = style, marker=marker, markersize = markersize, markevery=markers_on, color=color)
        axes[2].set_ylabel("z", fontsize=fontsize, labelpad=0.3)
        axes[2].tick_params("y", labelsize=fontsize)
        index += 1
    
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

def plot_four_comparisons_walls(path_list : list[str],
                          legend : list[str],
                          keys : list[str],
                          title : str = "",
                          all_colors = [],
                          save_path = "",
                          show_plot = False):

    def load_all_for_key(key):
        triples = []
        for path in path_list:
            with h5py.File(path, "r") as f:
                arr = np.asarray(f[key])
                x_vals = arr[:, 0]
                y_vals = arr[:, 1]
                z_vals = arr[:, 2]
                triples.append((x_vals, y_vals, z_vals))
        return triples

    def compute_limits(triples, pad_ratio=0.02):
        x_all = np.concatenate([t[0] for t in triples])
        y_all = np.concatenate([t[1] for t in triples])
        z_all = np.concatenate([t[2] for t in triples])

        def lims(a):
            amin, amax = np.nanmin(a), np.nanmax(a)
            if amin == amax:
                d = 1.0 if amin == 0 else abs(amin) * 0.05
                return amin - d, amax + d
            span = amax - amin
            pad = span * pad_ratio
            return amin - pad, amax + pad

        return lims(x_all), lims(y_all), lims(z_all)

    def plot_to_axis(ax, key, curves, curve_indices, colors_for_axes, markers):
        (xmin, xmax), (ymin, ymax), (zmin, zmax) = compute_limits(curves)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_zlim(zmin, zmax)

        handles = []

        for i, (x, y, z) in enumerate(curves):
            if i not in curve_indices: 
                continue
            color = None
            if colors_for_axes and i < len(colors_for_axes) and colors_for_axes[i]:
                color = colors_for_axes[i]
            markers_on = np.arange(1, len(x), int((len(x))/20))
            h_main, = ax.plot(x, y, z,
                              label=(legend[i] if i < len(legend) else None),
                              color=color, linewidth=1.8, marker=markers[i], markevery = markers_on, linestyle = linestyles[i])
            handles.append(h_main)
            ax.scatter(x[0], y[0], z[0], color = "black", s = 40)

        ax.set_xlabel("x", fontsize=fontsize - 5, labelpad=12)
        ax.set_ylabel("y", fontsize=fontsize - 5, labelpad=12)
        ax.set_zlabel("z", fontsize=fontsize - 5, labelpad=12)

        n_major = 3  
        ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=n_major))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=n_major))
        ax.zaxis.set_major_locator(mticker.MaxNLocator(nbins=n_major))

        fmt = mticker.FormatStrFormatter('%.3f')  

        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)
        ax.zaxis.set_major_formatter(fmt)
        
        tickpad = 7

        ax.xaxis.set_tick_params(pad=tickpad)
        ax.yaxis.set_tick_params(pad=tickpad)
        ax.zaxis.set_tick_params(pad=tickpad)
        ax.tick_params(labelsize=fontsize - 5)
        
        ax.grid(True, linestyle=':', linewidth=0.6, alpha=0.6)

        return handles

    fig_width = MPL_PARAMS_RECT_PDF_FOUR_TRAJECTORIES_WALLS["figure.figsize"][0]
    fig_height = MPL_PARAMS_RECT_PDF_FOUR_TRAJECTORIES_WALLS["figure.figsize"][1]
    markers =  MPL_PARAMS_RECT_PDF_FOUR_TRAJECTORIES_WALLS["markers"]
    markersize = MPL_PARAMS_RECT_PDF_FOUR_TRAJECTORIES_WALLS["markersize"]
    linestyles = MPL_PARAMS_RECT_PDF_FOUR_TRAJECTORIES_WALLS["linestyles"]
    lg = MPL_PARAMS_RECT_PDF_FOUR_TRAJECTORIES_WALLS["legend"]
    fontsize = MPL_PARAMS_RECT_PDF_FOUR_TRAJECTORIES_WALLS["font.size"]

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams["font.serif"] = ["STIXGeneral"]
    
    curve_mult_indices = [[0, 1], [0, 1], [0, 2], [0, 2]]

    fig = plt.figure(1)
    fig.set_figwidth(fig_width)
    fig.set_figheight(fig_height)

    if not all_colors or len(all_colors) != len(keys):
        all_colors = [None] * len(keys)

    global_handles = []
    for grid_idx, (key, curve_indices, color_set) in enumerate(zip(keys, curve_mult_indices, all_colors), start=1):
        ax = fig.add_subplot(2, 2, grid_idx, projection="3d")
        curves = load_all_for_key(key)
        handles = plot_to_axis(ax, key, curves, curve_indices, color_set, markers)
        if grid_idx == 1: 
            global_handles = handles
        elif grid_idx == 3: 
            global_handles += [handles[1]]

    if legend:
        ncol = len(legend) if lg.get("max_ncol") in (None, 0) else min(len(global_handles), lg["max_ncol"])    
        fig.legend(
            global_handles,
            [h.get_label() for h in global_handles],
            loc=lg.get("loc", "upper center"),
            ncol=ncol,
            bbox_to_anchor=lg.get("bbox_to_anchor", (0.5, 0.98)),
            frameon = True, 
            fontsize=fontsize, 
            prop={'size':fontsize-4}
        )
    if save_path:
        plt.savefig(save_path, format='pdf', dpi=200, bbox_inches='tight', pad_inches=0.5)
    if show_plot:
        plt.show()
    plt.close(fig)