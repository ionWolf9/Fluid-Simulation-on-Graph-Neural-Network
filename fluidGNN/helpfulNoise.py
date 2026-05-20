import torch
from fluidGNN import graphDynamicsModel


#Επιστρέφει τυχαίο θόρυβο
def randNoisePositionSeq(
        positionSeq: torch.tensor,    # positionSeq = ακολουθία θέσεων απο σωματίδια. Μορφη (nparticles, 6, dim).
        lastStepNoise):   # lastNoise = απόκλιση του θορύβου στο τελευταίο βήμα

  velocitySeq = graphDynamicsModel.time_diff(positionSeq)

  # Πρέπει η κλίμακα θορύβου στην ταχύτητα στο τελευταίο βήμα να είναι σταθερή.
  numOfVel = velocitySeq.shape[1]
  velocitySeqNoise = torch.randn(
      list(velocitySeq.shape)) * (lastStepNoise/numOfVel**0.5)

  # Βάζει τυχαίο θόρυβο στην ταχύτητα.
  velocitySeqNoise = torch.cumsum(velocitySeqNoise, dim=1)

  # ολοκλήρωμα Euler με dt = 1 
  positionSeqNoise = torch.cat([  # Θορύβος θέσεων αλλάζει απο το αθροισμα των θορύβων ταχυτητας
      torch.zeros_like(velocitySeqNoise[:, 0:1]),
      torch.cumsum(velocitySeqNoise, dim=1)], dim=1)

  return positionSeqNoise
