# test_backend.py
import numpy as np
from fcv1_backend import FCV1Backend

backend = FCV1Backend()
obs = backend.reset()

print("initial:", obs.shape)
print(obs)

for i in range(3):
    obs, traj = backend.step(np.array([1.0, 0.0, 1.0]))

    print("\nshot", i)
    print("state shape:", obs.shape)
    print("state:", obs)
    print("trajectory length:", len(traj))
    print("first traj item:", traj[0] if traj else None)
    print("last traj item:", traj[-1] if traj else None)
