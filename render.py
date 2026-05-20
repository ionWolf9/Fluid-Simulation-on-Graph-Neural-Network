import pickle
import numpy as np
import matplotlib.pyplot as plt
from absl import app, flags

flags.DEFINE_string("rollout_dir", None, help="Directory where rollout.pkl is located")
flags.DEFINE_string("rollout_name", None, help="Name of rollout file without .pkl")
flags.DEFINE_integer("stride", 1, help="Frame stride")
FLAGS = flags.FLAGS


def main(_):
    # Load rollout
    path = f"{FLAGS.rollout_dir}{FLAGS.rollout_name}.pkl"
    with open(path, "rb") as f:
        data = pickle.load(f)

    # Build full trajectory (initial + predicted)
    trajectory = np.concatenate(
        [data["initial_positions"], data["predicted_rollout"]], axis=0
    )

    bounds = data["metadata"]["bounds"]
    dims = trajectory.shape[2]
    num_steps = trajectory.shape[0]

    if dims != 2:
        raise ValueError("This viewer supports only 2D rollouts.")

    # Live matplotlib window
    plt.ion()
    fig, ax = plt.subplots(figsize=(6, 6))

    for i in range(0, num_steps, FLAGS.stride):
        ax.clear()

        pos = trajectory[i]

        ax.scatter(pos[:, 0], pos[:, 1], s=2, color="blue")

        ax.set_xlim(bounds[0])
        ax.set_ylim(bounds[1])
        ax.set_aspect("equal")
        ax.set_title(f"Frame {i}/{num_steps}")

        plt.pause(0.001)

    plt.ioff()
    plt.show()


if __name__ == "__main__":
    app.run(main)
