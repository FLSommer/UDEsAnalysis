import h5py
import numpy as np
from dataclasses import dataclass

@dataclass
class LossPaths: 
    name: str
    path_fnn_adam_train: str
    path_fnn_adam_val: str
    path_fnn_bfgs_train: str
    path_fnn_bfgs_val: str
    path_lstm_adam_train: str
    path_lstm_adam_val: str
    path_lstm_bfgs_train: str
    path_lstm_bfgs_val: str

@dataclass
class LossStats: 
    start_train: float
    start_val: float
    end_train: float
    end_val: float
    min_train: float
    min_val: float
    max_train: float
    max_val: float

def get_statistics_for_loss(train_path : str, val_path : str) -> LossStats: 
    with h5py.File(train_path, "r") as train_loss_file: 
        train_losses = np.array(train_loss_file["losses"])
    with h5py.File(val_path, "r") as val_loss_file: 
        val_losses = np.array(val_loss_file["losses"])
    loss_stats = LossStats(
        start_train = train_losses[0],
        start_val = val_losses[0],
        end_train = train_losses[-1], 
        end_val = val_losses[-1],
        min_train = np.min(train_losses),
        min_val = np.min(val_losses),
        max_train = np.max(train_losses),
        max_val = np.max(val_losses),
    )
    return loss_stats
    

def write_losses_for_single_exp(loss_paths: LossPaths, output_path: str) -> None:
    # Phase 1
    loss_stats_fnn_adam = get_statistics_for_loss(loss_paths.path_fnn_adam_train, loss_paths.path_fnn_adam_val)
    loss_stats_lstm_adam = get_statistics_for_loss(loss_paths.path_lstm_adam_train, loss_paths.path_lstm_adam_val)
    # Phase 2
    loss_stats_fnn_bfgs = get_statistics_for_loss(loss_paths.path_fnn_bfgs_train, loss_paths.path_fnn_bfgs_val)
    loss_stats_lstm_bfgs = get_statistics_for_loss(loss_paths.path_lstm_bfgs_train, loss_paths.path_lstm_bfgs_val)
    with open(output_path, "w") as f: 
        f.write("#############################################\n")
        f.write(f"##     Losses for{loss_paths.name}        ##\n")
        f.write("############################################# \n\n")
        f.write("############### Phase1 - Adam - FNN ################\n")
        f.write(f"start_train: {loss_stats_fnn_adam.start_train}\n\n")
        f.write(f"start_val: {loss_stats_fnn_adam.start_val}\n\n")
        f.write(f"end_train:  {loss_stats_fnn_adam.end_train}\n\n")
        f.write(f"end_val: {loss_stats_fnn_adam.end_val}\n\n")
        f.write(f"min_train: {loss_stats_fnn_adam.min_train}\n\n")
        f.write(f"min_val: {loss_stats_fnn_adam.min_val}\n\n")
        f.write(f"max_train:  {loss_stats_fnn_adam.max_train}\n\n")
        f.write(f"max_val: {loss_stats_fnn_adam.max_val}\n\n")
        f.write("#############################################\n")
        f.write("############### Phase1 - Adam - LSTM ################\n")
        f.write(f"start_train: {loss_stats_lstm_adam.start_train}\n\n")
        f.write(f"start_val: {loss_stats_lstm_adam.start_val}\n\n")
        f.write(f"end_train:  {loss_stats_lstm_adam.end_train}\n\n")
        f.write(f"end_val: {loss_stats_lstm_adam.end_val}\n\n")
        f.write(f"min_train: {loss_stats_lstm_adam.min_train}\n\n")
        f.write(f"min_val: {loss_stats_lstm_adam.min_val}\n\n")
        f.write(f"max_train:  {loss_stats_lstm_adam.max_train}\n\n")
        f.write(f"max_val: {loss_stats_lstm_adam.max_val}\n\n")
        f.write("#############################################\n")
        f.write("#############################################\n")
        f.write("############### Phase2 - BFGS - FNN ################\n")
        f.write(f"start_train: {loss_stats_fnn_bfgs.start_train}\n\n")
        f.write(f"start_val: {loss_stats_fnn_bfgs.start_val}\n\n")
        f.write(f"end_train:  {loss_stats_fnn_bfgs.end_train}\n\n")
        f.write(f"end_val: {loss_stats_fnn_bfgs.end_val}\n\n")
        f.write(f"min_train: {loss_stats_fnn_bfgs.min_train}\n\n")
        f.write(f"min_val: {loss_stats_fnn_bfgs.min_val}\n\n")
        f.write(f"max_train:  {loss_stats_fnn_bfgs.max_train}\n\n")
        f.write(f"max_val: {loss_stats_fnn_bfgs.max_val}\n\n")
        f.write("#############################################\n")
        f.write("############### Phase2 - BFGS - LSTM ################\n")
        f.write(f"start_train: {loss_stats_lstm_bfgs.start_train}\n\n")
        f.write(f"start_val: {loss_stats_lstm_bfgs.start_val}\n\n")
        f.write(f"end_train:  {loss_stats_lstm_bfgs.end_train}\n\n")
        f.write(f"end_val: {loss_stats_lstm_bfgs.end_val}\n\n")
        f.write(f"min_train: {loss_stats_lstm_bfgs.min_train}\n\n")
        f.write(f"min_val: {loss_stats_lstm_bfgs.min_val}\n\n")
        f.write(f"max_train:  {loss_stats_lstm_bfgs.max_train}\n\n")
        f.write(f"max_val: {loss_stats_lstm_bfgs.max_val}\n\n")



def write_losses_for_loss_convergence(fnn_train: list[float], fnn_val: list[float], lstm_train: list[float], lstm_val: list[float], exp_numbers: list[str], output_path: str):
    with open(output_path, "w") as f:
        f.write("###########################################\n")
        f.write(f"##                Loss Convergence        ##\n")
        f.write("###########################################\n\n")
        for fnn_train, fnn_val, lstm_train, lstm_val, exp_number  in zip(fnn_train, fnn_val, lstm_train, lstm_val, exp_numbers):  
            f.write(f"##                Num Traj: {exp_number}               ##\n")
            f.write(f"Adam_FNN_Train_End: {fnn_train}\n")
            f.write(f"Adam_FNN_Val_End: {fnn_val}\n")
            f.write("#############################################\n")
            f.write(f"Adam_LSTM_Train_End: {lstm_train}\n")
            f.write(f"Adam_LSTM_Val_End: {lstm_val}\n\n")


