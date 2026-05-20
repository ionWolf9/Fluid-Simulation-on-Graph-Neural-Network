import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def load_npz(path):
    data = np.load(path, allow_pickle=True)
    positions = data["positions"]          # shape (T, N, 2)
    particle_type = data["particleType"]  # shape (N,)
    return positions, particle_type

def visualize_2d(positions, interval=20):
    T, N, _ = positions.shape

    fig, ax = plt.subplots()
    scat = ax.scatter([], [], s=2)

    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)

    def update(frame):
        pos = positions[frame]
        scat.set_offsets(pos)
        ax.set_title(f"Frame {frame}/{T}")
        return scat,

    anim = FuncAnimation(fig, update, frames=T, interval=interval, blit=False)
    plt.show()

if __name__ == "__main__":
    positions, particleType = load_npz("data/Test.npz")
    visualize_2d(positions)
