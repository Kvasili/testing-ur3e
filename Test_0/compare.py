"""Overlay sim_trajectory.csv and robot_trajectory.csv joint by joint -> compare.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sim = np.genfromtxt("sim_trajectory.csv", delimiter=",", names=True)
real = np.genfromtxt("robot_trajectory.csv", delimiter=",", names=True)
names = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]

fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
for i, ax in enumerate(axes.flat):
    ax.plot(sim["t"], sim[f"q{i}"], label="MuJoCo")
    ax.plot(real["t"], real[f"q{i}"], "--", label="robot")
    ax.set_title(names[i]); ax.set_ylabel("rad"); ax.grid(alpha=0.3)
for ax in axes[1]:
    ax.set_xlabel("time [s]")
axes[0, 0].legend()
fig.tight_layout()
fig.savefig("compare.png", dpi=120)

n = min(len(sim), len(real))
err = np.max([np.abs(sim[f"q{i}"][:n] - real[f"q{i}"][:n]).max() for i in range(6)])
print(f"max joint difference sim vs robot: {err:.4f} rad  -> compare.png")
