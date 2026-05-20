import os
import glob
import re
import json
import numpy as np
import torch
from tqdm import tqdm

from fluidGNN import graphDynamicsModel
from fluidGNN import helpfulNoise
from fluidGNN import readMetadata
from fluidGNN import dataLoader

INPUT_SEQUENCE_LENGTH = 6
NUM_PARTICLE_TYPES = 9
KINEMATIC_PARTICLE_ID = 3

# Σκληροκωδικοποιημένες ρυθμίσεις
DATA_PATH = "data/"
MODEL_PATH = "models/"
NTRAINING_STEPS = int(600000)
NSAVE_STEPS = 100
LR_INIT = 0.0001
LR_DECAY = 0.1
LR_DECAY_STEPS = int(500000)
NOISE_STD = 0.00067



def optimizer_to(optim, device: torch.device):
    for param in optim.state.values():
        if isinstance(param, torch.Tensor):
            param.data = param.data.to(device)
            if param._grad is not None:
                param._grad.data = param._grad.data.to(device)
        elif isinstance(param, dict):
            for subparam in param.values():
                if isinstance(subparam, torch.Tensor):
                    subparam.data = subparam.data.to(device)
                    if subparam._grad is not None:
                        subparam._grad.data = subparam._grad.data.to(device)


def getSimul(metadata, acc_noise_std, vel_noise_std, device):
    normalization_stats = {
        'acceleration': {
            'mean': torch.FloatTensor(metadata['acc_mean']).to(device),
            'std': torch.sqrt(torch.FloatTensor(metadata['acc_std']) ** 2 +
                              acc_noise_std ** 2).to(device),
        },
        'velocity': {
            'mean': torch.FloatTensor(metadata['vel_mean']).to(device),
            'std': torch.sqrt(torch.FloatTensor(metadata['vel_std']) ** 2 +
                              vel_noise_std ** 2).to(device),
        },
    }

    if "nNodesIn" in metadata and "nEdgeIn" in metadata:
        nNodesIn = metadata['nNodesIn']
        nEdgeIn = metadata['nEdgeIn']
    else:
        nNodesIn = 37 if metadata['dim'] == 3 else 30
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
        particlesType=NUM_PARTICLE_TYPES,
        particle_type_embedding_size=16,
        boundary_clamp_limit=metadata.get("boundary_augment", 1.0),
        device=device)

    return simulator


def train(device: torch.device):
    metadata = readMetadata.readUtiliyData(DATA_PATH)

    simulator = getSimul(metadata, NOISE_STD, NOISE_STD, device)
    simulator = simulator.to(device)
    optimizer = torch.optim.Adam(simulator.parameters(), lr=LR_INIT)
    step = 0


    simulator.train()

    dl = dataLoader.samplesOfDataLoader(
        path=f'{DATA_PATH}train.npz',
        inputLengthSeq=INPUT_SEQUENCE_LENGTH,
        batch_size=2,
        shuffle=True
    )


    nstepsCounter = True
    try:
        while nstepsCounter:
            for example in dl:
                position = example[0][0].to(device)
                particleType = example[0][1].to(device)
                nParticlesForExampl = example[0][2].to(device)

                labels = example[1].to(device)

                samplNoise = helpfulNoise.randNoisePositionSeq(
                    position, lastStepNoise=NOISE_STD).to(device)

                nonKinematic = (particleType != KINEMATIC_PARTICLE_ID).to(device)
                samplNoise *= nonKinematic.view(-1, 1, 1)

                predAcc, realAcc = simulator.predictAccelerations(
                    nextPositions=labels,
                    positionSeqNoise=samplNoise,
                    positionSeq=position,
                    nParticlesForExampl=nParticlesForExampl,
                    particleTypes=particleType
                )

                loss = (predAcc - realAcc) ** 2
                loss = loss.sum(dim=-1)
                numOfNonKinematic = nonKinematic.sum()
                loss = torch.where(nonKinematic.bool(),
                                   loss, torch.zeros_like(loss))
                loss = loss.sum() / numOfNonKinematic

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                lr_new = LR_INIT * (LR_DECAY ** (step / LR_DECAY_STEPS))
                for param in optimizer.param_groups:
                    param['lr'] = lr_new

                print(f'Training step: {step}/{NTRAINING_STEPS}. Loss: {loss}.', flush=True)

                if step % NSAVE_STEPS == 0:
                    simulator.save(os.path.join(MODEL_PATH, f'model-{step}.pt'))
                    
                if step >= NTRAINING_STEPS:
                    nstepsCounter = False
                    break

                step += 1

    except KeyboardInterrupt:
        pass

    simulator.save(os.path.join(MODEL_PATH, f'model-{step}.pt'))
    

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    train(device)