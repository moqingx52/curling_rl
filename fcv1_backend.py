# fcv1_backend.py
import numpy as np
import simulator


class FCV1Backend:
    def __init__(self, shot_per_team=8, applied_rule=0, safe_mode=True, emulate_two_teams=True):
        self.sim = simulator.StoneSimulator()
        self.shot_per_team = shot_per_team
        self.applied_rule = applied_rule
        self.safe_mode = safe_mode
        self.emulate_two_teams = emulate_two_teams
        self.state = None
        self.shot = 0
        self.last_trajectory = None

    def reset(self):
        # 内部统一存成 2D: 16 stones x 2 coords
        self.state = np.zeros((2 * self.shot_per_team, 2), dtype=np.float64)
        self.shot = 0
        self.last_trajectory = None
        return self.state.copy()

    def step(self, action):
        vx, vy, spin = action

        spin_sign = 1 if spin >= 0 else -1
        team_turn = self.shot % 2
        # Observed behavior for current simulator.so build:
        # team_number=1 can segfault in native code.
        # Keep a safe default and allow opt-out for advanced debugging.
        team_number = 0 if self.safe_mode else team_turn
        sim_state = self.state
        team_size = self.shot_per_team

        if self.emulate_two_teams and team_turn == 1:
            # Reorder [A stones, B stones] -> [B stones, A stones] so the
            # active team appears as team 0 to the native backend.
            sim_state = np.concatenate(
                [self.state[team_size:], self.state[:team_size]],
                axis=0,
            )

        next_state, trajectory = self.sim.simulator(
            sim_state,
            int(self.shot),
            float(vx),
            float(vy),
            int(spin_sign),
            int(team_number),
            int(self.shot_per_team),
            int(self.applied_rule),
        )

        next_state = np.asarray(next_state, dtype=np.float64)

        # simulator 输出可能是 (2,8,2)，这里压回 (16,2)
        if next_state.ndim == 3:
            next_state = next_state.reshape(-1, 2)

        if self.emulate_two_teams and team_turn == 1:
            # Convert internal [B, A] ordering back to external [A, B].
            next_state = np.concatenate(
                [next_state[team_size:], next_state[:team_size]],
                axis=0,
            )

        self.state = next_state
        self.last_trajectory = trajectory
        self.shot += 1

        return self.state.copy(), trajectory
