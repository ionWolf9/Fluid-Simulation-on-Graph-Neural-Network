import pickle
import numpy as np
import matplotlib.pyplot as plt
import os

ROLL_PATH = "./rollouts/rollout_ex1.pkl"

COLOR_MAP = {
    0: "blue",
    3: "green",
    8: "black"
}

def get_colors(particle_types):
    return [COLOR_MAP.get(int(t), "blue") for t in particle_types]

def visualize(pred, types, max_frames=None):
    colors = get_colors(types)

    total_frames = pred.shape[0]
    if max_frames is None:
        max_frames = total_frames
    else:
        max_frames = min(max_frames, total_frames)

    print(f"Visualizing {max_frames}/{total_frames} frames")

    plt.figure(figsize=(6, 6))

    for frame in range(max_frames):
        plt.clf()

        plt.scatter(
            pred[frame, :, 0],
            pred[frame, :, 1],
            s=5,
            c=colors,
            edgecolors="none"
        )

        plt.title(f"Predicted Frame {frame}")
        plt.xlim(-1.0, 0.6)
        plt.ylim(-0.2, 1.0)

        plt.pause(0.01)

    print("Visualization finished.")

def main():
    if not os.path.exists(ROLL_PATH):
        print("Rollout file not found:", ROLL_PATH)
        return

    print("Loading rollout:", ROLL_PATH)
    with open(ROLL_PATH, "rb") as f:
        data = pickle.load(f)

    pred = data["predicted_rollout"]
    types = data["particle_types"]

    visualize(pred, types, max_frames=500)

if __name__ == "__main__":
    main()
