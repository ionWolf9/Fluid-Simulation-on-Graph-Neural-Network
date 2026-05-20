from typing import List
import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing


def createMlp(inputSize: int, hiddenSizes: List[int], outputSize: int = None, outputAct: nn.Module = nn.Identity, act: nn.Module = nn.ReLU) -> nn.Module:

    layers = []
    allSizes = [inputSize] + hiddenSizes

    # Hidden layers
    for inDim, outDim in zip(allSizes[:-1], allSizes[1:]):
        layers.append(nn.Linear(inDim, outDim))
        layers.append(act())

    # Output layer (optional)
    if outputSize is not None:
        layers.append(nn.Linear(allSizes[-1], outputSize))
        layers.append(outputAct())

    return nn.Sequential(*layers)



class Encoder(nn.Module):

  def __init__(self, nNodeInFeatures: int, nNodeOutFeatures: int, nEdgesInFeatures: int, nEdgesOutFeatures: int, mlpLayers: int, hiddenMlpsDim: int):
   
    super(Encoder, self).__init__()
    # Encode node features as an MLP
    self.node_fn = nn.Sequential(*[createMlp(nNodeInFeatures,
                                             [hiddenMlpsDim
                                              for _ in range(mlpLayers)],
                                             nNodeOutFeatures),
                                   nn.LayerNorm(nNodeOutFeatures)])
    # Encode edge features as an MLP
    self.edge_fn = nn.Sequential(*[createMlp(nEdgesInFeatures,
                                             [hiddenMlpsDim
                                              for _ in range(mlpLayers)],
                                             nEdgesOutFeatures),
                                   nn.LayerNorm(nEdgesOutFeatures)])

  def forward(self, x: torch.tensor, edgeFeatures: torch.tensor):
   
    return self.node_fn(x), self.edge_fn(edgeFeatures)


class InteractionNetwork(MessagePassing):
  def __init__(self, nNodesIn: int, nNodesOut: int, nEdgeIn: int, nEdgeOut: int, mlpLayers: int, hiddenMlpsDim: int ):
   
    # Aggregate features from neighbors
    super(InteractionNetwork, self).__init__(aggr='add')
    # Node MLP
    self.node_fn = nn.Sequential(*[createMlp(nNodesIn + nEdgeOut,
                                             [hiddenMlpsDim
                                              for i in range(mlpLayers)],
                                             nNodesOut),
                                   nn.LayerNorm(nNodesOut)])
    # Edge MLP
    self.edge_fn = nn.Sequential(*[createMlp(nNodesIn + nNodesIn + nEdgeIn,
                                             [hiddenMlpsDim
                                              for i in range(mlpLayers)],
                                             nEdgeOut),
                                   nn.LayerNorm(nEdgeOut)])

  def forward(self, x: torch.tensor, edge_index: torch.tensor, edgeFeatures: torch.tensor):
 
    xResdual = x

    x, edgeFeatures = self.propagate(
        edge_index=edge_index, x=x, edgeFeatures=edgeFeatures)

    return x + xResdual, edgeFeatures + edgeFeatures

  def message(self, x_i: torch.tensor, x_j: torch.tensor, edgeFeatures: torch.tensor) -> torch.tensor:
    
    edgeFeatures = torch.cat([x_i, x_j, edgeFeatures], dim=-1)
    self._edgeFeatures = self.edge_fn(edgeFeatures) 
    return self._edgeFeatures  

  def update(self, x_updated: torch.tensor, x: torch.tensor, edgeFeatures: torch.tensor):
    
    x_updated = torch.cat([x_updated, x], dim=-1)
    x_updated = self.node_fn(x_updated)
    return x_updated, self._edgeFeatures


class Processor(MessagePassing):

  def __init__( self, nNodesIn: int, nNodesOut: int, nEdgeIn: int, nEdgeOut: int, messageMassingSteps: int, mlpLayers: int, hiddenMlpsDim: int ):
    
    super(Processor, self).__init__(aggr='max')
    self.gnn_stacks = nn.ModuleList([
        InteractionNetwork( nNodesIn=nNodesIn, nNodesOut=nNodesOut, nEdgeIn=nEdgeIn, nEdgeOut=nEdgeOut, mlpLayers=mlpLayers, hiddenMlpsDim=hiddenMlpsDim) for _ in range(messageMassingSteps)])

  def forward(self,
              x: torch.tensor,
              edge_index: torch.tensor,
              edgeFeatures: torch.tensor):
    
    for gnn in self.gnn_stacks:
      x, edgeFeatures = gnn(x, edge_index, edgeFeatures)
    return x, edgeFeatures


class Decoder(nn.Module):
 

  def __init__( self, nNodesIn: int, nNodesOut: int, mlpLayers: int, hiddenMlpsDim: int):
    
    super(Decoder, self).__init__()
    self.node_fn = createMlp(
        nNodesIn, [hiddenMlpsDim for _ in range(mlpLayers)], nNodesOut)

  def forward(self, x: torch.tensor):
    
  
    return self.node_fn(x)


class EncodeProcessDecode(nn.Module):
  def __init__(self, nNodeInFeatures: int, nNodeOutFeatures: int, nEdgesInFeatures: int, hiddenDim: int, messageMassingSteps: int, mlpLayers: int, hiddenMlpsDim: int ):
    
    super(EncodeProcessDecode, self).__init__()
    self._encoder = Encoder(
        nNodeInFeatures=nNodeInFeatures,
        nNodeOutFeatures=hiddenDim,
        nEdgesInFeatures=nEdgesInFeatures,
        nEdgesOutFeatures=hiddenDim,
        mlpLayers=mlpLayers,
        hiddenMlpsDim=hiddenMlpsDim
    )
    self._processor = Processor(
        nNodesIn=hiddenDim,
        nNodesOut=hiddenDim,
        nEdgeIn=hiddenDim,
        nEdgeOut=hiddenDim,
        messageMassingSteps=messageMassingSteps,
        mlpLayers=mlpLayers,
        hiddenMlpsDim=hiddenMlpsDim
    )
    self._decoder = Decoder(
        nNodesIn=hiddenDim,
        nNodesOut=nNodeOutFeatures,
        mlpLayers=mlpLayers,
        hiddenMlpsDim=hiddenMlpsDim
    )

  def forward(self, x: torch.tensor, edge_index: torch.tensor, edgeFeatures: torch.tensor):
    
    x, edgeFeatures = self._encoder(x, edgeFeatures)
    x, edgeFeatures = self._processor(x, edge_index, edgeFeatures)
    x = self._decoder(x)
    return x
