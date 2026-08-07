# export_npz.py
import numpy as np
from harvard_dataset import load_data_without_bart

def main():
    train_X, train_Y, csmap, im, hollow_mask = load_data_without_bart(
        chosen_patient="P01",
        sub_spokes_per_frame=16,
    )
    np.savez("P01_sub16.npz",
             train_X=train_X,
             train_Y=train_Y,
             csmap=csmap,
             im=im,
             hollow_mask=hollow_mask)

if __name__ == "__main__":
    main()