import os
import torch
import numpy as np
from fluidGNN import graphDynamicsModel
from fluidGNN import readMetadata
from fluidGNN import dataLoader

INPUT_SEQUENCE_LENGTH = 6
DATA_PATH = "data/"
MODEL_PATH = "models/"
VALID_FILE = "valid.npz"
MODEL_FILE = "model-300.pt"   # Βάλε εδώ το checkpoint που θες να κάνεις validate
KINEMATIC_PARTICLE_ID = 3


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


def validate(device):
    print("Loading metadata...")
    metadata = readMetadata.readUtiliyData(DATA_PATH)

    print("Building simulator...")
    simulator = getSimul(metadata, device)
    simulator.load(os.path.join(MODEL_PATH, MODEL_FILE))
    simulator = simulator.to(device)
    simulator.eval()

    print("Loading validation dataset...")
    dl = dataLoader.samplesOfDataLoader(
        path=os.path.join(DATA_PATH, VALID_FILE),
        inputLengthSeq=INPUT_SEQUENCE_LENGTH,
        batch_size=1,
        shuffle=False
    )

    total_loss = 0.0
    total_frames = 0

    with torch.no_grad():
        for example in dl:
            position = example[0][0].to(device)          # (N, 6, 2)
            particleType = example[0][1].to(device)      # (N,)
            nParticlesForExampl = example[0][2].to(device)
            labels = example[1].to(device)               # (N, 2)

            predAcc, realAcc = simulator.predictAccelerations(
                next_positions=labels,
                position_sequence_noise=torch.zeros_like(position),
                position_sequence=position,
                nParticlesForExampl=nParticlesForExampl,
                particleTypes=particleType
            )

            loss = (predAcc - realAcc) ** 2
            loss = loss.sum(dim=-1)

            non_kinematic_mask = (particleType != KINEMATIC_PARTICLE_ID)
            loss = torch.where(non_kinematic_mask, loss, torch.zeros_like(loss))

            loss = loss.sum() / non_kinematic_mask.sum()

            total_loss += loss.item()
            total_frames += 1

    print(f"\nValidation MSE: {total_loss / total_frames}")
    return total_loss / total_frames


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    validate(device)
