from analysis.b03_FIELD_PLOTTER import FieldPlotter
from utils.u01_PATH_GENERATOR import PathGenerator


def plot_fluid_field(vel_field, root_folder, field_name): 
    plotter = FieldPlotter(vel_field)
    path_generator = PathGenerator(root_folder)
    save_path = path_generator.get_fluid_field_figure_paths(field_name)
    
    if field_name == "Vortex": 
        plotter.plot_vortex_field(save_path)
    elif field_name == "Interpolated": 
        plotter.plot_interpolated_field(save_path)