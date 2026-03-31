import numpy as np
import matplotlib.pyplot as plt
import h5py

from analysis.a00_SHARED_VARIABLE import LINEWIDTH, MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS, MPL_PARAMS_RECT_PDF_LOSS_OVER_TIME

def plot_losses(path_array: list[list[str]], legend: list[str], colors: list[str],  linestyles: list[str], save_path = "", show_plot = False, epochs_adam = 300, epochs_bfgs = 200):
    fig_width = MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["figure.figsize"][0]
    fig_height = MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["figure.figsize"][1]
    fontsize = MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["font.size"]
    markers =  MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["markers"]
    markersize = MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["markersize"]
    colors = MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["colors"]

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams["font.serif"] = ["STIXGeneral"]

    fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=False)
    # first el. is left border
    ax.set_position([0.08, 0.2, 0.9, 0.62])

    all_losses = []
    for loss_curve_paths, color, style, marker, label,  in zip(path_array, colors, linestyles, markers, legend):
        loss_curve = []
        for curve_section_paths in loss_curve_paths:
            with h5py.File(curve_section_paths, "r") as curve_section: 
                loss_curve += curve_section["losses"]

        markers_on = np.arange(1, len(loss_curve), int((len(loss_curve))/20))
        all_losses += loss_curve
        ax.plot(range(1, len(loss_curve) + 1), loss_curve, linewidth = LINEWIDTH, color=color, linestyle = style, \
            marker=marker, markevery=markers_on, markersize = markersize, label = label)
    
    max_loss = np.max(all_losses)
    min_loss = np.min(all_losses)
    transition = 0
    for curve_section_path_index in range(len(path_array[0])-1):
        with h5py.File(path_array[0][curve_section_path_index], "r") as curve_section: 
            transition += len(curve_section["losses"])
        ax.plot([transition, transition], [min_loss, max_loss], linestyle = "--", c = "grey")
    
    split = epochs_adam
    total_epochs = epochs_adam + epochs_bfgs
    split_rel = split / total_epochs 

    left_center  = split_rel / 2
    right_center = split_rel + (1 - split_rel) / 2
    ax.text(left_center, 0.95, "Adam",
            transform=ax.transAxes, ha="center", va="top", fontsize = fontsize)

    ax.text(right_center, 0.95, "L-BFGS",
            transform=ax.transAxes, ha="center", va="top", fontsize = fontsize)

    ax.set_xlabel('Epoch', fontsize=fontsize, labelpad=0.3)
    ax.set_ylabel('Loss', fontsize=fontsize, labelpad=0.3)
    ax.set_yscale("log")
    ax.tick_params(axis='both', labelsize=fontsize)

    handles, labels_leg = ax.get_legend_handles_labels()
    ax.margins(0.075)
    fig.legend(
        handles, labels_leg,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        ncol=len(labels_leg),
        frameon=True,
        prop={'size': fontsize-6},
        columnspacing=1.0,
        handletextpad=0.5
    )

    if save_path: 
        fig.savefig(
            save_path,
            format="pdf",
            bbox_inches=None,   # wichtig
            pad_inches=0        # wichtig
        )

    if show_plot: 
        plt.show()
    plt.close(fig)


def plot_loss_vs_samples(avg_distances_models, number_training_traj, _colors, linestyles, legend, save_path = "", show_plot = False): 
    fig_width = MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["figure.figsize"][0]
    fig_height = MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["figure.figsize"][1]
    fontsize = MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["font.size"]
    markers =  MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["markers"]
    markersize = MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["markersize"]
    colors = MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["colors"]
    legend_adjust = MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["legend_adjust"]

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams["font.serif"] = ["STIXGeneral"]

    fig = plt.figure(layout='tight')
    fig.set_figwidth(fig_width)
    fig.set_figheight(fig_height)
    for distances, color, style, marker, label,  in zip(avg_distances_models, colors, linestyles, markers, legend): 
        plt.plot(number_training_traj, distances, color=color, linewidth = LINEWIDTH,  linestyle = style,\
                  label = label, marker=marker, markersize = markersize)
    
    plt.xlabel('Number of Training Samples', fontsize=fontsize, labelpad=0.3)
    plt.ylabel('Losses after Training', fontsize=fontsize, labelpad=0.3)
    plt.yscale("log")
    
    ax = plt.gca()
    handles, labels_leg = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels_leg,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=len(labels_leg),
        frameon=True,
        prop={'size': fontsize-4},
        columnspacing=1.0,
        handletextpad=0.5
    )
    #fig.subplots_adjust(top=legend_adjust)
    fig.tight_layout(rect=[0, 0, 1, legend_adjust + 0.075])
    plt.tick_params(axis='both', labelsize=fontsize)
    if save_path: 
        plt.savefig(save_path, format='pdf', dpi=200, bbox_inches='tight')
    if show_plot: 
        plt.show()
    plt.close(fig)

def plot_error_over_time(distances_fnn, distances_lstm, distances_woh, timesteps_tspan_1, timesteps_tspan_2, save_path, show_plot = False):
        fig_width = MPL_PARAMS_RECT_PDF_LOSS_OVER_TIME["figure.figsize"][0]
        fig_height = MPL_PARAMS_RECT_PDF_LOSS_OVER_TIME["figure.figsize"][1]
        fontsize = MPL_PARAMS_RECT_PDF_LOSS_OVER_TIME["font.size"]
        markers =  MPL_PARAMS_RECT_PDF_LOSS_OVER_TIME["markers"]
        markersize = MPL_PARAMS_RECT_PDF_LOSS_OVER_TIME["markersize"]
        colors = MPL_PARAMS_RECT_PDF_LOSS_OVER_TIME["colors"]
        legend_adjust = MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["legend_adjust"]

        plt.rcParams['font.family'] = 'serif'
        plt.rcParams["font.serif"] = ["STIXGeneral"]

        fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=False)
        # first el. is left border
        ax.set_position([0.08, 0.2, 0.9, 0.62])
        markers_on = np.arange(1, len(timesteps_tspan_2), int((len(timesteps_tspan_2))/20))
        ax.plot(timesteps_tspan_2, distances_fnn, linewidth = LINEWIDTH, color=colors[0], linestyle = "-", marker=markers[0], markevery=markers_on, markersize = markersize, label = "FNN")
        ax.plot(timesteps_tspan_2, distances_lstm, linewidth = LINEWIDTH, color=colors[1], linestyle = "-", marker=markers[1], markevery=markers_on, markersize = markersize, label = "LSTM")
        ax.plot(timesteps_tspan_2, distances_woh, linewidth = LINEWIDTH, color=colors[2], linestyle = "--", label = "WOH")


        ax.set_xlabel('t', fontsize=fontsize, labelpad=0.3)
        ax.set_ylabel('relative error', fontsize=fontsize, labelpad=0.3)

        ax.tick_params(axis='both', labelsize=fontsize)

        # Transition Line between tspan_1 and t_span_2
        all_distances = np.concatenate((np.array(distances_fnn), np.array(distances_lstm), np.array(distances_woh)))
        ax.plot([timesteps_tspan_1[-1], timesteps_tspan_1[-1]], [np.min(all_distances), np.max(all_distances)], linestyle = "--", c = "grey")
        
        split = timesteps_tspan_1[-1]
        total_epochs = timesteps_tspan_2[-1]
        split_rel = split / total_epochs 

        left_center  = split_rel / 2
        right_center = split_rel + (1 - split_rel) / 2
        ax.text(left_center, 0.95, "Training",
                transform=ax.transAxes, ha="center", va="top", fontsize = fontsize)

        ax.text(right_center, 0.95, "Extrapolation",
                transform=ax.transAxes, ha="center", va="top", fontsize = fontsize)

        
        handles, labels_leg = ax.get_legend_handles_labels()

        handles, labels_leg = ax.get_legend_handles_labels()
        ax.margins(0.075)
        fig.legend(
            handles, labels_leg,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.985),
            ncol=len(labels_leg),
            frameon=True,
            prop={'size': fontsize-6},
            columnspacing=1.0,
            handletextpad=0.5
        )

        # feste Ränder statt tight_layout / bbox_inches='tight'
        #fig.subplots_adjust(left=0.18, right=0.98,bottom=0.16,top=legend_adjust)
            #fig.subplots_adjust(top=legend_adjust)
        #fig.tight_layout(rect=[0, 0, 1, legend_adjust+0.05])
        if save_path: 
            fig.savefig(
                save_path,
                format="pdf",
                bbox_inches=None,   # wichtig
                pad_inches=0        # wichtig
            )

        if show_plot: 
            plt.show()
        plt.close(fig)


def plot_losses_without_bfgs(path_array: list[list[str]], legend: list[str], colors: list[str],  linestyles: list[str], save_path = "", show_plot = False):
        fig_width = MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["figure.figsize"][0]
        fig_height = MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["figure.figsize"][1]
        fontsize = MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["font.size"]
        markers =  MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["markers"]
        markersize = MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["markersize"]
        colors = MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS["colors"]

        plt.rcParams['font.family'] = 'serif'
        plt.rcParams["font.serif"] = ["STIXGeneral"]

        
        plt.clf()
        fig = plt.figure(layout='tight')
        fig.set_figwidth(fig_width)
        fig.set_figheight(fig_height)
        
        all_losses = []
        for loss_curve_paths, color, style, marker, label,  in zip(path_array, colors, linestyles, markers, legend):
            loss_curve = []
            for curve_section_paths in loss_curve_paths:
                if "bfgs" in str(curve_section_paths) or "BFGS" in str(curve_section_paths): 
                    continue
                with h5py.File(curve_section_paths, "r") as curve_section: 
                    loss_curve += curve_section["losses"]
            markers_on = np.arange(1, len(loss_curve), int((len(loss_curve))/20))
            all_losses += loss_curve
            plt.plot(range(1, len(loss_curve) + 1), loss_curve, linewidth = LINEWIDTH, color=color, linestyle = style, marker=marker, markersize = markersize, markevery=markers_on)
        
        plt.xlabel('Epoch', fontsize=fontsize, labelpad=0.3)
        plt.ylabel('Loss', fontsize=fontsize, labelpad=0.3)
        plt.legend(legend,loc="upper right", fontsize=fontsize, prop={'size':fontsize-4})
        
        plt.tick_params(axis='both', labelsize=fontsize)
        if save_path: 
            plt.savefig(save_path, format='pdf', dpi=200, bbox_inches='tight')
        if show_plot: 
            plt.show()
        plt.close(fig)
