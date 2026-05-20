import os
import pickle
import numpy as np
import torch
from tqdm import tqdm

from fluidGNN import graphDynamicsModel
from fluidGNN import readMetadata
from fluidGNN import dataLoader

INPUT_SEQUENCE_LENGTH = 6
KINEMATIC_PARTICLE_ID = 3

DATA_PATH = "data/"
MODEL_PATH = "models/"
OUTPUT_PATH = "rollouts/"
MODEL_FILE = "model-300.pt"
OUTPUT_BASENAME = "rollout_ex0"


def getSimul(metadata, device):
    normalization_stats = {
        'acceleration': {
            'mean': torch.FloatTensor(metadata['acc_mean']).to(device),
            'std': torch.FloatTensor(metadata['acc_std']).to(device),
        },
        'velocity': {
            'mean': torch.FloatTensor(metadata['vel_mean']).to(device),
            'std': torch.FloatTensor(metadata['vel_std']).to(device),
        },
    }

    if "nNodesIn" in metadata and "nEdgeIn" in metadata:
        nNodesIn = metadata['nNodesIn']
        nEdgeIn = metadata['nEdgeIn']
    else:
        nNodesIn = 30
        nEdgeIn = metadata['dim'] + 1

    simulator = graphDynamicsModel.LearnedSimulator(
        particle_dimensions=metadata['dim'],
        nNodesIn=nNodesIn,
        nEdgeIn=nEdgeIn,
        hiddenDim=128,
        messageMassingSteps=10,
        mlpLayers=2,
        hiddenMlpsDim=128,
        connectivity_radius=metadata['default_connectivity_radius'],
        boundaries=np.array(metadata['bounds']),
        normalization_stats=normalization_stats,
        particlesType=9,
        particle_type_embedding_size=16,
        boundary_clamp_limit=metadata.get("boundary_augment", 1.0),
        device=device)

    return simulator


def rollout(simulator, positions, particle_types, n_particles, metadata, device):
    """
    positions: (T, N, dim)
    """

    # Split into initial + ground truth
    initial_positions = positions[:INPUT_SEQUENCE_LENGTH]          # (6, N, dim)
    gt_positions = positions[INPUT_SEQUENCE_LENGTH:]               # (T-6, N, dim)

    # Prepare window in correct shape (1, N, 6, dim)
    current_window = initial_positions.permute(1, 0, 2).unsqueeze(0).contiguous()

    predictions = []
    nsteps = gt_positions.shape[0]

    for step in tqdm(range(nsteps), total=nsteps):
        # Prepare input for simulator: (N, 6, dim)
        current_positions = current_window[0].contiguous()

        next_pos = simulator.predict_positions(
            current_positions=current_positions,
            nParticlesForExampl=n_particles,
            particleTypes=particle_types
        )   # (N, dim)

        # Apply kinematic mask
        kinematic_mask = (particle_types == KINEMATIC_PARTICLE_ID).bool()
        next_pos = torch.where(
            kinematic_mask[:, None],
            gt_positions[step],
            next_pos
        )

        predictions.append(next_pos)

        # Slide window: remove oldest frame, append new one
        next_pos_expanded = next_pos.unsqueeze(1)  # (N, 1, dim)

        current_window = torch.cat(
            [current_window[:, :, 1:], next_pos_expanded.unsqueeze(0)],
            dim=2
        ).contiguous()

    predictions = torch.stack(predictions)                         # (nsteps, N, dim)
    loss = ((predictions - gt_positions) ** 2).mean()

    output = {
        "initial_positions": initial_positions.cpu().numpy(),
        "predicted_rollout": predictions.cpu().numpy(),
        "ground_truth_rollout": gt_positions.cpu().numpy(),
        "particle_types": particle_types.cpu().numpy(),
        "metadata": metadata,
        "loss": loss.item()
    }

    return output, loss.item()


def run_rollout(device):
    metadata = readMetadata.readUtiliyData(DATA_PATH)
    simulator = getSimul(metadata, device)

    model_path = os.path.join(MODEL_PATH, MODEL_FILE)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")

    simulator.load(model_path)
    simulator.to(device)
    simulator.eval()

    if not os.path.exists(OUTPUT_PATH):
        os.makedirs(OUTPUT_PATH)

    # Load test trajectory
    positions_np, ptype = dataLoader.loadData(f"{DATA_PATH}test.npz")
    positions = torch.tensor(positions_np).float().to(device)      # (T, N, dim)

    particle_types = torch.full(
        (positions.shape[1],), ptype, dtype=torch.int64
    ).to(device)

    n_particles = torch.tensor([positions.shape[1]], dtype=torch.int32).to(device)

    rollout_dict, loss = rollout(
        simulator,
        positions,
        particle_types,
        n_particles,
        metadata,
        device
    )

    print(f"Rollout loss: {loss}")

    filename = os.path.join(OUTPUT_PATH, f"{OUTPUT_BASENAME}.pkl")
    with open(filename, "wb") as f:
        pickle.dump(rollout_dict, f)

    print("Saved rollout to:", filename)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    run_rollout(device)
