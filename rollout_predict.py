import torch
import numpy as np
import pickle
import os

from fluidGNN import GraphDynamicsModel
from fluidGNN import reading_utils
from fluidGNN import dataLoader
from fluidGNN.train import rollout, _get_simulator, INPUT_SEQUENCE_LENGTH

# ---------------- CONFIG ----------------

DATA_PATH = "./data/"
MODEL_PATH = "./models/model-220000.pt"
OUTPUT_PATH = "./rollouts/"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------------------

def main():
    print("Loading metadata...")
    metadata = reading_utils.read_metadata(DATA_PATH, "rollout")

    print("Loading simulator...")
    simulator = _get_simulator(
        metadata,
        acc_noise_std=0.0,
        vel_noise_std=0.0,
        device=DEVICE
    )
    simulator.load(MODEL_PATH)
    simulator.to(DEVICE)
    simulator.eval()

    print("Loading test dataset...")
    ds = dataLoader.get_data_loader_by_trajectories(path=f"{DATA_PATH}test.npz")

    if not os.path.exists(OUTPUT_PATH):
        os.makedirs(OUTPUT_PATH)

    print("Running rollout...")
    with torch.no_grad():
        for example_i, features in enumerate(ds):
            positions = features[0].to(DEVICE)
            particle_type = features[1].to(DEVICE)

            if len(features) == 4:
                n_particles_per_example = torch.tensor([int(features[3])], dtype=torch.int32).to(DEVICE)
            else:
                n_particles_per_example = torch.tensor([int(features[2])], dtype=torch.int32).to(DEVICE)

            nsteps = positions.shape[1] - INPUT_SEQUENCE_LENGTH

            rollout_dict, loss = rollout(
                simulator,
                positions,
                particle_type,
                n_particles_per_example,
                nsteps,
                DEVICE
            )

            rollout_dict["loss"] = loss.mean().item()
            rollout_dict["metadata"] = metadata

            filename = os.path.join(OUTPUT_PATH, f"rollout_ex{example_i}.pkl")
            with open(filename, "wb") as f:
                pickle.dump(rollout_dict, f)

            print(f"Saved: {filename} | Loss: {loss.mean().item()}")

    print("Rollout completed.")

if __name__ == "__main__":
    main()
