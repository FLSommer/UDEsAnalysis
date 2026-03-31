import numpy as np
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import matplotlib.ticker as mticker
import h5py
import re
from pathlib import Path

from analysis.a00_SHARED_VARIABLE import COLORS_MODEL_COMP_ALL
from utils.u01_PATH_GENERATOR import PathGenerator







MPL_PARAMS_3D_GRID = {
    "figure.figsize": (16, 9),
    "figure.figsize.row": (16, 6),
    "font.size": 32,
    "legend.loc": "upper center",
    "legend.ncol": 2,
    "single.axislabels": True, 
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "scatter.s": 200,
    "scatter.s.row": 40, # Different plotting strategy, needs different marker size
    "wspace": 0.2,   
    "hspace": 0.3,  
    "save.pad_inches.legend": 0.15,
    "save.pad_inches": 0.8, 
    "save.pad_left": 0.25, 
    "save.pad_right": 0.25, 
    "save.pad_bottom": 0.2, 
    "save.pad_top": 0.05,
    "labelpad": 26, 
    "tickpad": 15, 
}

SMALL_PADDING = 0.35
MEDIUM_PADDING = 0.15
LARGE_PADDING = 1.8

MPL_PARAMS_3D_GRID_PADDING_LEFT = {
    "save.pad_inches.legend": 0.15,
    "save.pad_inches": 0.8, 
    "save.pad_left": LARGE_PADDING, 
    "save.pad_right": SMALL_PADDING, 
    "save.pad_bottom": MEDIUM_PADDING, 
    "save.pad_top": MEDIUM_PADDING, 
}

MPL_PARAMS_3D_GRID_PADDING_RIGHT = {
    "save.pad_inches.legend": 0.15,
    "save.pad_inches": 0.8, 
    "save.pad_left": SMALL_PADDING, 
    "save.pad_right": LARGE_PADDING, 
    "save.pad_bottom": MEDIUM_PADDING, 
    "save.pad_top": MEDIUM_PADDING, 
}



def get_final_postions(ftle_file_path): 
    final_positions = []
    with h5py.File(ftle_file_path, "r") as file: 
        num_traj = len(file.keys()) - 1 # One Dataset is "Parameters" and not a trajectory
        for i in range(num_traj): 
            traj_key = str(i+1)
            final_positions.append(file[traj_key][-1][:3])
    return np.array(final_positions)


def plot_final_positions(root_folder, experiment_names, mpl_params=MPL_PARAMS_3D_GRID, save_path = "", show_plot = True):
    
    path_generator = PathGenerator(root_folder)
    colors = {"Reference": "C0", "FNN": "C1", "LSTM": "C2"}

    # Matplotlib-Parameter setzen
    rc_params = {k: v for k, v in mpl_params.items() if k in plt.rcParams}
    plt.rcParams.update(rc_params)

    n_experiments = len(experiment_names)
    base_width, base_height = mpl_params.get("figure.figsize", (8, 6))
    fig = plt.figure(figsize=(base_width, base_height))

    scatter_size = mpl_params.get("scatter.s", 20)

    all_points = []
    traj_data = []
    for experiment_name in experiment_names:
        ref_ftle_traj, _, _, _, fnn_ftle_traj, _, lstm_ftle_traj, _ = \
            path_generator.get_ftle_traj_analysis_paths(experiment_name)

        final_pos_ref = get_final_postions(ref_ftle_traj)
        final_pos_fnn = get_final_postions(fnn_ftle_traj)
        final_pos_lstm = get_final_postions(lstm_ftle_traj)

        traj_data.append((experiment_name, final_pos_ref, final_pos_fnn, final_pos_lstm))
        all_points.extend([final_pos_ref, final_pos_fnn, final_pos_lstm])

    all_points = np.vstack(all_points)
    mins = all_points.min(axis=0)
    maxs = all_points.max(axis=0)

    for col, (experiment_name, final_pos_ref, final_pos_fnn, final_pos_lstm) in enumerate(traj_data):
        # Ref vs. FNN
        ax1 = fig.add_subplot(2, n_experiments, col + 1, projection="3d")
        ax1.scatter(final_pos_ref[:, 0], final_pos_ref[:, 1], final_pos_ref[:, 2],
                    color=colors["Reference"], s=scatter_size, label="Reference")
        ax1.scatter(final_pos_fnn[:, 0], final_pos_fnn[:, 1], final_pos_fnn[:, 2],
                    color=colors["FNN"], s=scatter_size, label="FNN")
        ax1.set_title(f"{experiment_name}\nRef vs. FNN")
        ax1.set_xlim(mins[0], maxs[0]); ax1.set_ylim(mins[1], maxs[1]); ax1.set_zlim(mins[2], maxs[2])

        # Ref vs. LSTM
        ax2 = fig.add_subplot(2, n_experiments, n_experiments + col + 1, projection="3d")
        ax2.scatter(final_pos_ref[:, 0], final_pos_ref[:, 1], final_pos_ref[:, 2],
                    color=colors["Reference"], s=scatter_size, label="Reference")
        ax2.scatter(final_pos_lstm[:, 0], final_pos_lstm[:, 1], final_pos_lstm[:, 2],
                    color=colors["LSTM"], s=scatter_size, label="LSTM")
        ax2.set_title(f"{experiment_name}\nRef vs. LSTM")
        ax2.set_xlim(mins[0], maxs[0]); ax2.set_ylim(mins[1], maxs[1]); ax2.set_zlim(mins[2], maxs[2])

    # Legend
    dummy_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=colors["Reference"], markersize=8, label="Reference"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=colors["FNN"], markersize=8, label="FNN"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=colors["LSTM"], markersize=8, label="LSTM"),
    ]
    fig.legend(dummy_handles, ["Reference", "FNN", "LSTM"],
               loc=mpl_params.get("legend.loc", "upper center"),
               ncol=mpl_params.get("legend.ncol", 3),
               bbox_to_anchor=(0.5, 0.98))

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.subplots_adjust(
        wspace=mpl_params.get("wspace", 0.2),
        hspace=mpl_params.get("hspace", 0.3)
    )


    plt.savefig(save_path, bbox_inches="tight")
    if show_plot: 
        plt.show()

# MARK: Paper
def plot_final_positions_woh_row(root_folder, experiment_names, mpl_params=MPL_PARAMS_3D_GRID, save_path = "", show_plot = True):
    """
    Plot final particle positions for multiple experiments in 3D.

    Parameters
    ----------
    root_folder : str
        Base directory containing experiment data.
    experiment_names : list of str
        Experiment identifiers.
    mpl_params : dict, optional
        Matplotlib settings for layout and styling.
    save_path : str, optional
        Output path for the figure.
    show_plot : bool, optional
        If True, display the plot.

    Notes
    -----
    - Compares reference final positions with WOH, FNN, and LSTM results.
    - Uses shared axis limits across all subplots.
    - Arranges comparisons in a row-wise 3D grid.
    """
    path_generator = PathGenerator(root_folder)
    colors = {"Reference": "C0", "FNN": "C1", "LSTM": "C2", "WOH": "C3"}
    markers = {"Reference": "o", "FNN": "X", "LSTM": "^", "WOH": "*"}
    legend_fontsize = mpl_params.get("font.size", 30)
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams["font.serif"] = ["STIXGeneral"]

    rc_params = {k: v for k, v in mpl_params.items() if k in plt.rcParams}
    plt.rcParams.update(rc_params)

    n_experiments = len(experiment_names)
    base_width, base_height = mpl_params.get("figure.figsize.row", (16, 9))
    fig = plt.figure(5, figsize=(base_width, base_height))

    scatter_size = mpl_params.get("scatter.s.row", 18)
    fontsize = mpl_params.get("font.size", 18)
    markersize = 14

    all_points = []
    traj_data = []
    for experiment_name in experiment_names:
        ref_ftle_traj, _, woh_ftle_traj, _, fnn_ftle_traj, _, lstm_ftle_traj, _ = \
            path_generator.get_test_paths_for_clustering(experiment_name)

        final_pos_ref = get_final_postions(ref_ftle_traj)
        final_pos_woh = get_final_postions(woh_ftle_traj)
        final_pos_fnn = get_final_postions(fnn_ftle_traj)
        final_pos_lstm = get_final_postions(lstm_ftle_traj)

        traj_data.append((experiment_name, final_pos_ref, final_pos_woh, final_pos_fnn, final_pos_lstm))
        all_points.extend([final_pos_ref, final_pos_woh, final_pos_fnn, final_pos_lstm])

    all_points = np.vstack(all_points)
    mins = all_points.min(axis=0)
    maxs = all_points.max(axis=0)

    for col, (experiment_name, final_pos_ref, final_pos_woh, final_pos_fnn, final_pos_lstm) in enumerate(traj_data):
        #Ref  vs. WOH
        
        ax0 = fig.add_subplot(n_experiments, 3, col + 1, projection="3d")
        ax0.scatter(final_pos_ref[:, 0], final_pos_ref[:, 1], final_pos_ref[:, 2],
                    color=colors["Reference"], marker=markers["Reference"],  s=scatter_size, label="Reference")
        ax0.scatter(final_pos_woh[:, 0], final_pos_woh[:, 1], final_pos_woh[:, 2],
                    color=colors["WOH"], marker=markers["WOH"], s=scatter_size, label="WOH")
        ax0.set_xlim(mins[0], maxs[0]); ax0.set_ylim(mins[1], maxs[1]); ax0.set_zlim(mins[2], maxs[2])
        

        # Ref vs. FNN
        ax1 = fig.add_subplot(n_experiments, 3, n_experiments + col + 1, projection="3d")
        ax1.scatter(final_pos_ref[:, 0], final_pos_ref[:, 1], final_pos_ref[:, 2],
                    color=colors["Reference"], marker=markers["Reference"],  s=scatter_size, label="Reference")
        ax1.scatter(final_pos_fnn[:, 0], final_pos_fnn[:, 1], final_pos_fnn[:, 2],
                    color=colors["FNN"], marker=markers["FNN"], s=scatter_size, label="FNN")
        ax1.set_xlim(mins[0], maxs[0]); ax1.set_ylim(mins[1], maxs[1]); ax1.set_zlim(mins[2], maxs[2])

        # Ref vs. LSTM
        ax2 = fig.add_subplot(n_experiments, 3, 2 * n_experiments + col + 1, projection="3d")
        ax2.scatter(final_pos_ref[:, 0], final_pos_ref[:, 1], final_pos_ref[:, 2],
                    color=colors["Reference"], marker=markers["Reference"], s=scatter_size, label="Reference")
        ax2.scatter(final_pos_lstm[:, 0], final_pos_lstm[:, 1], final_pos_lstm[:, 2],
                    color=colors["LSTM"], marker=markers["LSTM"], s=scatter_size, label="LSTM")
        ax2.set_xlim(mins[0], maxs[0]); ax2.set_ylim(mins[1], maxs[1]); ax2.set_zlim(mins[2], maxs[2])

    if mpl_params.get("single.axislabels", False):
        labelpad = mpl_params.get("labelpad", 20)
        tickpad  = mpl_params.get("tickpad", 8)

        for ax in (ax0, ax1, ax2):
            ax.set_xlabel(mpl_params.get("xlabel", "x"), fontsize=fontsize, labelpad=labelpad)
            ax.set_ylabel(mpl_params.get("ylabel", "y"), fontsize=fontsize, labelpad=labelpad)
            ax.set_zlabel(mpl_params.get("zlabel", "z"), fontsize=fontsize, labelpad=labelpad + 4)

            ax.xaxis.set_tick_params(pad=tickpad)
            ax.yaxis.set_tick_params(pad=tickpad)
            ax.zaxis.set_tick_params(pad=tickpad)

            n_major = 2

            ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=n_major))
            ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=n_major))
            ax.zaxis.set_major_locator(mticker.MaxNLocator(nbins=n_major))

            ax.tick_params(labelsize=fontsize-4)
    # Shared legend
    dummy_handles = [
        plt.Line2D([0], [0], marker=markers["Reference"], color="w", markerfacecolor=colors["Reference"], markersize=markersize, label="Reference"),
        plt.Line2D([0], [0], marker=markers["WOH"], color="w", markerfacecolor=colors["WOH"], markersize=markersize, label="WOH"),
        plt.Line2D([0], [0], marker=markers["FNN"], color="w", markerfacecolor=colors["FNN"], markersize=markersize, label="FNN"),
        plt.Line2D([0], [0], marker=markers["LSTM"], color="w", markerfacecolor=colors["LSTM"], markersize=markersize, label="LSTM"),
    ]
    fig.legend(dummy_handles, ["Reference", "WOH", "FNN", "LSTM"],
               loc=mpl_params.get("legend.loc", "upper center"),
               ncol=mpl_params.get("legend.ncol", 4),
               fontsize = legend_fontsize - 4,
            bbox_to_anchor=(0.5, 1.0))


    adjust_left   = 0.06
    adjust_right  = 0.9
    adjust_bottom = -0.5
    adjust_top    =  1.4

    adjust_wspace = 0.3
    adjust_hspace = 0
    fig.subplots_adjust(left=adjust_left, right=adjust_right, bottom=adjust_bottom, top=adjust_top,
                        wspace=adjust_wspace, hspace=adjust_hspace)

    if save_path: 
        plt.savefig(save_path, format='pdf', dpi=200)
    if show_plot: 
        plt.show()
    plt.close(fig)



def savefig_asymmetric_pad(fig, filepath,
                           pad_left=0.25, pad_right=0.25,
                           pad_bottom=0.20, pad_top=0.05,
                           dpi=300):
    """
    Save a figure with custom asymmetric padding.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    filepath : str
        Output file path.
    pad_left, pad_right, pad_bottom, pad_top : float, optional
        Padding added to each side of the tight bounding box.
    dpi : int, optional
        Resolution of the saved figure.

    Notes
    -----
    - Computes a tight bounding box and extends it asymmetrically.
    - Useful for fine control of whitespace around figures.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tight = fig.get_tightbbox(renderer).frozen()
    padded = Bbox.from_extents(
        tight.x0 - pad_left,
        tight.y0 - pad_bottom,
        tight.x1 + pad_right,
        tight.y1 + pad_top
    )

    fig.savefig(filepath, bbox_inches=padded, dpi=dpi)



def plot_final_positions_woh(
    root_folder,
    experiment_names,
    mpl_params=MPL_PARAMS_3D_GRID,
    save_path="",
    show_plot=True
):
    show_plot=False
    mpl_params_padding_left = MPL_PARAMS_3D_GRID_PADDING_LEFT
    mpl_params_padding_right = MPL_PARAMS_3D_GRID_PADDING_RIGHT
    path_generator = PathGenerator(root_folder)

    fontsize = mpl_params["font.size"]
    labelpad = mpl_params["labelpad"]

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams["font.serif"] = ["STIXGeneral"]
    colors = {"Reference": "C0", "FNN": "C1", "LSTM": "C2", "WOH": "C3"}
    markers = {"Reference": "o", "FNN": "X", "LSTM": "^", "WOH": "*"}

    rc_params = {k: v for k, v in mpl_params.items() if k in plt.rcParams}
    plt.rcParams.update(rc_params)

    def _sanitize(name: str) -> str:
        name = name.strip()
        name = re.sub(r"\s+", "_", name)
        name = re.sub(r"[^A-Za-z0-9_\-]+", "_", name)
        return name

    save_dir = None
    prefix = "final_positions"

    if save_path:
        p = Path(save_path)
        if p.suffix.lower() in {".pdf", ".png", ".svg", ".eps"}:
            save_dir = p.parent
            prefix = p.stem
        else:
            save_dir = p
            prefix = "final_positions"
        save_dir.mkdir(parents=True, exist_ok=True)

    all_points = []
    traj_data = []
    for experiment_name in experiment_names:
        ref_ftle_traj, _, woh_ftle_traj, _, fnn_ftle_traj, _, lstm_ftle_traj, _ = path_generator.get_test_paths_for_clustering(experiment_name)

        final_pos_ref = get_final_postions(ref_ftle_traj)
        final_pos_woh = get_final_postions(woh_ftle_traj)
        final_pos_fnn = get_final_postions(fnn_ftle_traj)
        final_pos_lstm = get_final_postions(lstm_ftle_traj)

        traj_data.append((experiment_name, final_pos_ref, final_pos_woh, final_pos_fnn, final_pos_lstm))
        all_points.extend([final_pos_ref, final_pos_woh, final_pos_fnn, final_pos_lstm])

    all_points = np.vstack(all_points)
    mins = all_points.min(axis=0)
    maxs = all_points.max(axis=0)

    base_width, base_height = mpl_params.get("figure.figsize", (8, 6))
    single_figsize = mpl_params.get("single.figure.figsize", (base_width, base_height))
    scatter_size = mpl_params.get("scatter.s", 20)
    print("Scatter size: ", scatter_size)

    out_ext = mpl_params.get("save.ext", "pdf").lstrip(".").lower()
    pad_inches = mpl_params.get("save.pad_inches", 0.02)
    dpi = mpl_params.get("save.dpi", 300)

    elev = mpl_params.get("view.elev", None)
    azim = mpl_params.get("view.azim", None)

    legend_replaces_top_right = mpl_params.get("legend.replaces_top_right", True)
    legend_replaces_col_index = mpl_params.get("legend.replaces_col_index", 1)  # 0-basiert (1 => 2. Experiment)

    generated = {
        "legend": None,
        "ref_vs_woh": [],
        "ref_vs_fnn": [],
        "ref_vs_lstm": []
    }

    def _make_scatter_fig(A, B, labelA, labelB, colorA, colorB, markerA, markerB, title=None):
        fig = plt.figure(figsize=single_figsize)
        ax = fig.add_subplot(111, projection="3d")

        ax.scatter(A[:, 0], A[:, 1], A[:, 2],
                   color=colorA, marker=markerA, s=scatter_size, label=labelA)
        ax.scatter(B[:, 0], B[:, 1], B[:, 2],
                   color=colorB, marker=markerB, s=scatter_size, label=labelB)

        ax.set_xlim(mins[0], maxs[0])
        ax.set_ylim(mins[1], maxs[1])
        ax.set_zlim(mins[2], maxs[2])

        if elev is not None or azim is not None:
            ax.view_init(elev=elev if elev is not None else ax.elev,
                         azim=azim if azim is not None else ax.azim)

        if mpl_params.get("single.title", False) and title:
            ax.set_title(title)
        
        ax.tick_params(axis="z", pad=12)

        if mpl_params.get("single.axislabels", False):
            ax.set_xlabel(mpl_params.get("xlabel", "x"), fontsize = fontsize, labelpad = labelpad)
            ax.set_ylabel(mpl_params.get("ylabel", "y"), fontsize = fontsize, labelpad = labelpad)
            ax.set_zlabel(mpl_params.get("zlabel", "z"), fontsize = fontsize, labelpad = labelpad)

        return fig

    for col_idx, (experiment_name, final_pos_ref, final_pos_woh, final_pos_fnn, final_pos_lstm) in enumerate(traj_data):
        exp = _sanitize(experiment_name)

        # 1) Ref vs WOH 
        skip_woh = (
            legend_replaces_top_right
            and len(experiment_names) >= 2
            and col_idx == legend_replaces_col_index
        )

        if not skip_woh:
            fig = _make_scatter_fig(
                A=final_pos_ref, B=final_pos_woh,
                labelA="Reference", labelB="WOH",
                colorA=colors["Reference"], colorB=colors["WOH"],
                markerA=markers["Reference"], markerB=markers["WOH"],
                title=f"{experiment_name} — Ref vs WOH"
            )
            if save_dir:
                fp = save_dir / f"{prefix}_{exp}_ref_vs_woh.{out_ext}"
                if col_idx == 0: 
                    pad_left   = mpl_params_padding_left.get("save.pad_left", 0.25)
                    pad_right  = mpl_params_padding_left.get("save.pad_right", 0.25)
                    pad_bottom = mpl_params_padding_left.get("save.pad_bottom", 0.20)
                    pad_top    = mpl_params_padding_left.get("save.pad_top", 0.05)
                else: 
                    pad_left   = mpl_params_padding_right.get("save.pad_left", 0.25)
                    pad_right  = mpl_params_padding_right.get("save.pad_right", 0.25)
                    pad_bottom = mpl_params_padding_right.get("save.pad_bottom", 0.20)
                    pad_top    = mpl_params_padding_right.get("save.pad_top", 0.05)

                savefig_asymmetric_pad(fig, fp,
                                    pad_left=pad_left, pad_right=pad_right,
                                    pad_bottom=pad_bottom, pad_top=pad_top,
                                    dpi=dpi)
                generated["ref_vs_woh"].append(str(fp))
            if show_plot:
                plt.show()
            plt.close(fig)

        # 2) Ref vs FNN
        fig = _make_scatter_fig(
            A=final_pos_ref, B=final_pos_fnn,
            labelA="Reference", labelB="FNN",
            colorA=colors["Reference"], colorB=colors["FNN"],
            markerA=markers["Reference"], markerB=markers["FNN"],
            title=f"{experiment_name} — Ref vs FNN"
        )
        if save_dir:
            fp = save_dir / f"{prefix}_{exp}_ref_vs_fnn.{out_ext}"
            if col_idx == 0: 
                pad_left   = mpl_params_padding_left.get("save.pad_left", 0.25)
                pad_right  = mpl_params_padding_left.get("save.pad_right", 0.25)
                pad_bottom = mpl_params_padding_left.get("save.pad_bottom", 0.20)
                pad_top    = mpl_params_padding_left.get("save.pad_top", 0.05)
            else: 
                pad_left   = mpl_params_padding_right.get("save.pad_left", 0.25)
                pad_right  = mpl_params_padding_right.get("save.pad_right", 0.25)
                pad_bottom = mpl_params_padding_right.get("save.pad_bottom", 0.20)
                pad_top    = mpl_params_padding_right.get("save.pad_top", 0.05)

            savefig_asymmetric_pad(fig, fp,
                                pad_left=pad_left, pad_right=pad_right,
                                pad_bottom=pad_bottom, pad_top=pad_top,
                                dpi=dpi)
            generated["ref_vs_fnn"].append(str(fp))
        if show_plot:
            plt.show()
        plt.close(fig)

        # 3) Ref vs LSTM
        fig = _make_scatter_fig(
            A=final_pos_ref, B=final_pos_lstm,
            labelA="Reference", labelB="LSTM",
            colorA=colors["Reference"], colorB=colors["LSTM"],
            markerA=markers["Reference"], markerB=markers["LSTM"],
            title=f"{experiment_name} — Ref vs LSTM"
        )
        if save_dir:
            fp = save_dir / f"{prefix}_{exp}_ref_vs_lstm.{out_ext}"

            # Left
            if col_idx == 0: 
                pad_left   = mpl_params_padding_left.get("save.pad_left", 0.25)
                pad_right  = mpl_params_padding_left.get("save.pad_right", 0.25)
                pad_bottom = mpl_params_padding_left.get("save.pad_bottom", 0.20)
                pad_top    = mpl_params_padding_left.get("save.pad_top", 0.05)
            else: 
                pad_left   = mpl_params_padding_right.get("save.pad_left", 0.25)
                pad_right  = mpl_params_padding_right.get("save.pad_right", 0.25)
                pad_bottom = mpl_params_padding_right.get("save.pad_bottom", 0.20)
                pad_top    = mpl_params_padding_right.get("save.pad_top", 0.05)

            savefig_asymmetric_pad(fig, fp,
                                pad_left=pad_left, pad_right=pad_right,
                                pad_bottom=pad_bottom, pad_top=pad_top,
                                dpi=dpi)

            generated["ref_vs_lstm"].append(str(fp))
        if show_plot:
            plt.show()
        plt.close(fig)


    if save_dir:
        legend_figsize = mpl_params.get("legend.figure.figsize", single_figsize) 
        fig_leg = plt.figure(figsize=legend_figsize)
        ax_leg = fig_leg.add_subplot(111)
        ax_leg.axis("off")
        marker_size_legend = 20
        handles = [
            plt.Line2D([0], [0], marker=markers["Reference"], linestyle="",
                       markerfacecolor=colors["Reference"], markeredgecolor=colors["Reference"],
                       markersize=marker_size_legend, label="Reference"),
            plt.Line2D([0], [0], marker=markers["FNN"], linestyle="",
                       markerfacecolor=colors["FNN"], markeredgecolor=colors["FNN"],
                       markersize=marker_size_legend, label="FNN"),
            plt.Line2D([0], [0], marker=markers["WOH"], linestyle="",
                       markerfacecolor=colors["WOH"], markeredgecolor=colors["WOH"],
                       markersize=marker_size_legend, label="WOH"),
            plt.Line2D([0], [0], marker=markers["LSTM"], linestyle="",
                       markerfacecolor=colors["LSTM"], markeredgecolor=colors["LSTM"],
                       markersize=marker_size_legend, label="LSTM"),
        ]

        ax_leg.legend(
            handles=handles,
            loc="center",
            ncol=mpl_params.get("legend.ncol", 2),  
            frameon=True,
            columnspacing=mpl_params.get("legend.columnspacing", 1.2),
            handletextpad=mpl_params.get("legend.handletextpad", 0.6),
            borderaxespad=0.0, 
            fontsize = 40
        )

        fp_leg = save_dir / f"{prefix}_legend.{out_ext}"
        fig_leg.savefig(fp_leg, bbox_inches="tight", pad_inches=pad_inches, dpi=dpi)
        generated["legend"] = str(fp_leg)

        if show_plot:
            plt.show()
        plt.close(fig_leg)

    return generated


