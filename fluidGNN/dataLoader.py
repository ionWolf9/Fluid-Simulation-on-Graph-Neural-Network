import torch
import numpy as np


def loadData(path):
    with np.load(path, allow_pickle=True) as f:
        positions = f["positions"]
        ptype = int(f["particleType"])
    return positions, ptype



class SamplesDataset(torch.utils.data.Dataset):
    def __init__(self, path, inputLengthSeq):
        super().__init__()

        self._positions, self._ptype = loadData(path)
        self._inputLengthSeq = inputLengthSeq
        self._length = self._positions.shape[0] - inputLengthSeq

    def __len__(self):
        return self._length

    def __getitem__(self, idx):
        time_idx = self._inputLengthSeq + idx

        seq = self._positions[time_idx - self._inputLengthSeq : time_idx]
        seq = np.transpose(seq, (1, 0, 2))

        particleType = np.full(seq.shape[0], self._ptype, dtype=int)
        label = self._positions[time_idx]

        return (seq, particleType, seq.shape[0]), label



def collate_fn(data):
    
    positionList = []
    particlesTypeList = []
    nParticlesListForExampl = []
    labelsList = []

    for ((positions, particleType, nParticlesForExampl), label) in data:
            positionList.append(positions)
            particlesTypeList.append(particleType)
            nParticlesListForExampl.append(nParticlesForExampl)
            labelsList.append(label)

    collateData = (
            (
                torch.tensor(np.vstack(positionList)).to(torch.float32).contiguous(),
                torch.tensor(np.concatenate(particlesTypeList)).contiguous(),
                torch.tensor(nParticlesListForExampl).contiguous(),
            ),
            torch.tensor(np.vstack(labelsList)).to(torch.float32).contiguous()
        )

    return collateData




def samplesOfDataLoader(path, inputLengthSeq, batch_size, shuffle=True):
    
    dataset = SamplesDataset(path, inputLengthSeq)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                                       pin_memory=True, collate_fn=collate_fn)


