import torch
import torch.nn as nn
import numpy as np
from fluidGNN import gnnModel
from torch_geometric.nn import radius_graph
from typing import Dict


class LearnedSimulator(nn.Module):

  def __init__(
          self,
          particle_dimensions: int,
          nNodesIn: int,
          nEdgeIn: int,
          hiddenDim: int,
          messageMassingSteps: int,
          mlpLayers: int,
          hiddenMlpsDim: int,
          connectivity_radius: float,
          boundaries: np.ndarray,
          normalization_stats: dict,
          particlesType: int,
          particle_type_embedding_size: int,
          boundary_clamp_limit: float = 1.0,
          device="cpu"
  ):
    
    super(LearnedSimulator, self).__init__()
    self._boundaries = boundaries
    self._connectivity_radius = connectivity_radius
    self._normalization_stats = normalization_stats
    self._particlesType = particlesType
    self._boundary_clamp_limit = boundary_clamp_limit

    # Particle type embedding has shape (9, 16)
    self._particle_type_embedding = nn.Embedding(
        particlesType, particle_type_embedding_size)

    # Initialize the EncodeProcessDecode
    self._encode_process_decode = gnnModel.EncodeProcessDecode(
        nNodeInFeatures=nNodesIn,
        nNodeOutFeatures=particle_dimensions,
        nEdgesInFeatures=nEdgeIn,
        hiddenDim=hiddenDim,
        messageMassingSteps=messageMassingSteps,
        mlpLayers=mlpLayers,
        hiddenMlpsDim=hiddenMlpsDim)

    self._device = device

  def forward(self):
    
    pass

  def _compute_graph_connectivity(
          self,
          nodeFeatures: torch.tensor,
          nParticlesForExampl: torch.tensor,
          radius: float,
          add_self_edges: bool = True):
    
    # Specify examples id for particles
    batch_ids = torch.cat(
        [torch.LongTensor([i for _ in range(n)])
         for i, n in enumerate(nParticlesForExampl)]).to(self._device)

    # radius_graph accepts r < radius not r <= radius
    # A torch tensor list of source and target nodes with shape (2, nedges)
    edge_index = radius_graph(
        nodeFeatures, r=radius, batch=batch_ids, loop=add_self_edges, max_num_neighbors=128)

    # The flow direction when using in combination with message passing is
    # "source_to_target"
    receivers = edge_index[0, :]
    senders = edge_index[1, :]

    return receivers, senders

  def _encoder_preprocessor(
          self,
          positionSeq: torch.tensor,
          nParticlesForExampl: torch.tensor,
          particleTypes: torch.tensor):
    
    nparticles = positionSeq.shape[0]
    most_recent_position = positionSeq[:, -1]  # (n_nodes, 2)
    velocity_sequence = time_diff(positionSeq)

    # Get connectivity of the graph with shape of (nparticles, 2)
    senders, receivers = self._compute_graph_connectivity(
        most_recent_position, nParticlesForExampl, self._connectivity_radius)
    nodeFeatures = []

    # Normalized velocity sequence, merging spatial an time axis.
    velocity_stats = self._normalization_stats["velocity"]
    normalized_velocity_sequence = (
        velocity_sequence - velocity_stats['mean']) / velocity_stats['std']
    flat_velocity_sequence = normalized_velocity_sequence.view(
        nparticles, -1)
    # There are 5 previous steps, with dim 2
    # nodeFeatures shape (nparticles, 5 * 2 = 10)
    nodeFeatures.append(flat_velocity_sequence)

    # Normalized clipped distances to lower and upper boundaries.
    # boundaries are an array of shape [num_dimensions, 2], where the second
    # axis, provides the lower/upper boundaries.
    boundaries = torch.tensor(
        self._boundaries, requires_grad=False).float().to(self._device)
    distance_to_lower_boundary = (
        most_recent_position - boundaries[:, 0][None])
    distance_to_upper_boundary = (
        boundaries[:, 1][None] - most_recent_position)
    distance_to_boundaries = torch.cat(
        [distance_to_lower_boundary, distance_to_upper_boundary], dim=1)
    normalized_clipped_distance_to_boundaries = torch.clamp(
        distance_to_boundaries / self._connectivity_radius,
        -self._boundary_clamp_limit, self._boundary_clamp_limit)
    # The distance to 4 boundaries (top/bottom/left/right)
    # nodeFeatures shape (nparticles, 10+4)
    nodeFeatures.append(normalized_clipped_distance_to_boundaries)

    # Particle type
    if self._particlesType > 1:
      particle_type_embeddings = self._particle_type_embedding( particleTypes)
      nodeFeatures.append(particle_type_embeddings)
    # Final nodeFeatures shape (nparticles, 30) for 2D (if  is not valid in training example)
    # 30 = 10 (5 velocity sequences*dim) + 4 boundaries + 16 particle embedding

    # Final nodeFeatures shape (nparticles, 31) for 2D
    # 31 = 10 (5 velocity sequences*dim) + 4 boundaries + 16 particle embedding + 1 material property

    # Collect edge features.
    edgeFeatures = []

    # Relative displacement and distances normalized to radius
    # with shape (nedges, 2)
    # normalized_relative_displacements = (
    #     torch.gather(most_recent_position, 0, senders) -
    #     torch.gather(most_recent_position, 0, receivers)
    # ) / self._connectivity_radius
    normalized_relative_displacements = (
        most_recent_position[senders, :] -
        most_recent_position[receivers, :]
    ) / self._connectivity_radius

    # Add relative displacement between two particles as an edge feature
    # with shape (nparticles, ndim)
    edgeFeatures.append(normalized_relative_displacements)

    # Add relative distance between 2 particles with shape (nparticles, 1)
    # Edge features has a final shape of (nparticles, ndim + 1)
    normalized_relative_distances = torch.norm(
        normalized_relative_displacements, dim=-1, keepdim=True)
    edgeFeatures.append(normalized_relative_distances)

    return (torch.cat(nodeFeatures, dim=-1),
            torch.stack([senders, receivers]),
            torch.cat(edgeFeatures, dim=-1))

  def _decoder_postprocessor(
          self,
          normalized_acceleration: torch.tensor,
          positionSeq: torch.tensor) -> torch.tensor:
    
    # Extract real acceleration values from normalized values
    acceleration_stats = self._normalization_stats["acceleration"]
    acceleration = (
        normalized_acceleration * acceleration_stats['std']
    ) + acceleration_stats['mean']

    # Use an Euler integrator to go from acceleration to position, assuming
    # a dt=1 corresponding to the size of the finite difference.
    most_recent_position = positionSeq[:, -1]
    most_recent_velocity = most_recent_position - positionSeq[:, -2]

    # TODO: Fix dt
    new_velocity = most_recent_velocity + acceleration  # * dt = 1
    new_position = most_recent_position + new_velocity  # * dt = 1
    return new_position

  def predict_positions(
          self,
          current_positions: torch.tensor,
          nParticlesForExampl: torch.tensor,
          particleTypes: torch.tensor) -> torch.tensor:
    
    nodeFeatures, edge_index, edgeFeatures = self._encoder_preprocessor(
            current_positions, nParticlesForExampl, particleTypes)
    predicted_normalized_acceleration = self._encode_process_decode(
        nodeFeatures, edge_index, edgeFeatures)
    nextPositions = self._decoder_postprocessor(
        predicted_normalized_acceleration, current_positions)
    return nextPositions

  def predictAccelerations(
          self,
          nextPositions: torch.tensor,
          positionSeqNoise: torch.tensor,
          positionSeq: torch.tensor,
          nParticlesForExampl: torch.tensor,
          particleTypes: torch.tensor):
    """Produces normalized and predicted acceleration targets.

    Args:
      nextPositions: Tensor of shape (nparticles_in_batch, dim) with the
        positions the model should output given the inputs.
      positionSeqNoise: Tensor of the same shape as `position_sequence`
        with the noise to apply to each particle.
      position_sequence: A sequence of particle positions. Shape is
        (nparticles, 6, dim). Includes current + last 5 positions.
      nParticlesForExampl: Number of particles per example. Default is 2
        examples per batch.
      particleTypes: Particle types with shape (nparticles).
      : Friction angle normalized by tan() with shape (nparticles).

    Returns:
      Tensors of shape (nparticles_in_batch, dim) with the predicted and target
        normalized accelerations.

    """

    # Add noise to the input position sequence.
    noisy_position_sequence = positionSeq + positionSeqNoise

    # Perform the forward pass with the noisy position sequence.
    nodeFeatures, edge_index, edgeFeatures = self._encoder_preprocessor(
            noisy_position_sequence, nParticlesForExampl, particleTypes)
    predicted_normalized_acceleration = self._encode_process_decode(
        nodeFeatures, edge_index, edgeFeatures)

    # Calculate the target acceleration, using an `adjusted_next_position `that
    # is shifted by the noise in the last input position.
    next_position_adjusted = nextPositions + positionSeqNoise[:, -1]
    target_normalized_acceleration = self._inverse_decoder_postprocessor(
        next_position_adjusted, noisy_position_sequence)
    # As a result the inverted Euler update in the `_inverse_decoder` produces:
    # * A target acceleration that does not explicitly correct for the noise in
    #   the input positions, as the `next_position_adjusted` is different
    #   from the true `next_position`.
    # * A target acceleration that exactly corrects noise in the input velocity
    #   since the target next velocity calculated by the inverse Euler update
    #   as `next_position_adjusted - noisy_position_sequence[:,-1]`
    #   matches the ground truth next velocity (noise cancels out).

    return predicted_normalized_acceleration, target_normalized_acceleration

  def _inverse_decoder_postprocessor(
          self,
          next_position: torch.tensor,
          positionSeq: torch.tensor):
    """Inverse of `_decoder_postprocessor`.

    Args:
      next_position: Tensor of shape (nparticles_in_batch, dim) with the
        positions the model should output given the inputs.
      position_sequence: A sequence of particle positions. Shape is
        (nparticles, 6, dim). Includes current + last 5 positions.

    Returns:
      normalized_acceleration (torch.tensor): Normalized acceleration.

    """
    prevPosition = positionSeq[:, -1]
    previous_velocity = prevPosition - positionSeq[:, -2]
    nextVelocity = next_position - prevPosition
    acceleration = nextVelocity - previous_velocity

    acceleration_stats = self._normalization_stats["acceleration"]
    normalized_acceleration = (
        acceleration - acceleration_stats['mean']) / acceleration_stats['std']
    return normalized_acceleration

  def save(
          self,
          path: str = 'model.pt'):
    """Save model state

    Args:
      path: Model path
    """
    torch.save(self.state_dict(), path)

  def load(
          self,
          path: str):
    """Load model state from file

    Args:
      path: Model path
    """
    self.load_state_dict(torch.load(path, map_location=torch.device('cpu')))


def time_diff(
        positionSeq: torch.tensor) -> torch.tensor:
  """Finite difference between two input position sequence

  Args:
    position_sequence: Input position sequence & shape(nparticles, 6 steps, dim)

  Returns:
    torch.tensor: Velocity sequence
  """
  return positionSeq[:, 1:] - positionSeq[:, :-1]
