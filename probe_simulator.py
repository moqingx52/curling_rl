import subprocess
import sys
from textwrap import dedent


def run_case(team_number: int) -> int:
    code = dedent(
        f"""
        import numpy as np
        import simulator

        sim = simulator.StoneSimulator()
        state = np.zeros((16, 2), dtype=np.float64)
        out, traj = sim.simulator(state, 0, 1.0, 0.0, 1, {team_number}, 8, 0)
        print("ok", np.asarray(out).shape, len(traj))
        """
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    print(f"team={team_number} exit={proc.returncode}")
    if proc.stdout.strip():
        print("stdout:", proc.stdout.strip())
    if proc.stderr.strip():
        print("stderr:", proc.stderr.strip())
    return proc.returncode


if __name__ == "__main__":
    print("Probe simulator argument safety")
    print("Expected safe return code: 0")
    print("Segfault return code usually: -11 or 139")
    for team in [0, 1]:
        run_case(team)
