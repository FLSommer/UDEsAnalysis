INFO_FOLDER = "Results"

# Python standard colors as hex: 
PYHTON_COLORS = [
    "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
    "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF"]
# For loss: 
COLORS = [ "#FF7F0E","#2CA02C",  "#FDB87C", "#7FA77F"]
COLORS_MODEL_COMP_ALL = ["#1F77B4", "#FF7F0E", "#2CA02C"] 
COLORS_FNN_COMP = ["#1F77B4", "#FF7F0E", "#7F7F7F"]
COLORS_LSTM_COMP = ["#1F77B4", "#7F7F7F", "#2CA02C"]

LINESTYLES = ["-", "-", "--", "--"]
LINEWIDTH = 2

MPL_PARAMS_RECT_PDF_WITH_TEST_LOSS = {
    "figure.figsize" : (16, 6),
    "font.size": 30,
    "linestyles":  ["-", "-", "--", "--"], 
    "markers": ["x", "^", "x", "^"], 
    "markersize": 10, 
    "colors": [ "#FF7F0E","#2CA02C",  "#FF7F0E", "#2CA02C"],
    #"colors": [ "black", "black",  "black", "black"]
    "legend_adjust": 0.8 # 0.9 for 16:9, 0.8 for 16:4.5
}
MPL_PARAMS_RECT_PDF_LOSS_OVER_TIME = {
    "figure.figsize" : (16, 6),
    "font.size": 30,
    "linestyles":  ["-", "-", "--", "--"], 
    "markers": ["x", "^", "x", "^"], 
    "markersize": 10, 
    "colors": [ "#FF7F0E","#2CA02C", "gray"],
    "legend_adjust": 0.8 # 0.9 for 16:9, 0.8 for 16:4.5
}

MPL_PARAMS_RECT_PDF_FOUR_TRAJECTORIES_WALLS= {
    "figure.figsize" : (12, 9),
    "font.size": 22,
    "linestyles":  ["-", "-", "-"], 
    "markers": ["", "x", "^"], 
    "markersize": 10, 
    # "colors": [ "#FF7F0E","#2CA02C",  "#FDB87C", "#7FA77F"]
    "colors": [ "black", "black",  "black", "black"],
    "legend": {
        "loc": "upper center",
        "bbox_to_anchor": (0.5, 0.965),  
        "frameon": True,
        "max_ncol": None                 
    }
}

# Default fontsize is 26 (matching with paper font size). 
# For some reason, the font is smaller for the "stacked" plots. 
# Therfore: Increase font by 2 pts. to 30
MPL_PARAMS_TRAJECTORIES_2D = {
    "figure.figsize" : (16, 9),
    "font.size": 30, 
    "linestyles":  ["-", "--", ":"], 
    "markers": ["", "x", "^"], 
    "colors": ["#1F77B4", "#FF7F0E", "#2CA02C"],
    "markersize": 10
}

# Default fontsize is 26 (matching with paper font size). 
# For some reason, the font is smaller for the "stacked" plots. 
# Therfore: Increase font by 2 pts. to 30
MPL_PARAMS_TRAJECTORIES_2D_WOH = {
    "figure.figsize" : (16, 9),
    "font.size": 30, 
    "linestyles":  ["-", "--", ":", "-."], 
    "markers": ["", "x", "^", ""], 
    "colors": ["#1F77B4", "#FF7F0E", "#2CA02C", "gray"],
    "markersize": 10
}

MPL_PARAMS_BASSET_2D_STACKED = {
    "figure.figsize" : (16, 9),
    "font.size": 20, 
    "linestyles":  ["--", ":"], 
    "markers": ["x", "^"], 
    "colors": ["black", "black"],
    "markersize": 10
}

MPL_PARAMS_BASSET_2D_STACKED_REF = {
    "figure.figsize" : (16, 9),
    "font.size": 30, 
    "linestyles":  ["-", "--", ":"], 
    "markers": ["", "x", "^"], 
    "colors": ["#1F77B4", "#FF7F0E", "#2CA02C"],
    "markersize": 10
}

MPL_PARAMS_RECT = {
    "figure.figsize" : (16, 9),
    "font.size": 20
}

FOUR_PLOTS_3D_CONFIG = {   
    "layout": {
        "wspace": -0.4, # +/- both possible
        "hspace": 0.1 
    }}

