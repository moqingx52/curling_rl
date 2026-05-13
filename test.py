from pathlib import Path
import numpy as np
import yaml
from stable_baselines3 import PPO
from curling_rl.envs import CurlingGameEnv
from curling_rl.robot import SB3GamePolicy, DemoRobotPolicy
from curling_rl.viz import render_ascii_sheet
cfg_path = Path("configs/game_default.yaml")
ppo_path = Path("artifacts/phase1_ppo_api.zip")  # 改成你的模型路径
seed = 0
with cfg_path.open("r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
ppo = SB3GamePolicy(PPO.load(str(ppo_path)))
demo = DemoRobotPolicy(cfg)
# PPO 作为 learner_team=0，Demo 作为对手自动出手
env = CurlingGameEnv(config_path=cfg_path, opponent_policy=demo, learner_team=0)
def show(title, obs):
    frame = render_ascii_sheet(
        stones=obs["stones"],
        tee=tuple(cfg["env"]["tee_position"]),
        delivery=tuple(cfg["env"]["delivery_position"]),
        sheet_width=float(cfg["simulator"]["sheet_width"]),
        house_radii=tuple(cfg["env"].get("house_radii", [0.15, 0.61, 1.22, 1.83])),
        grid_size=(61, 18),
    )
    print(f"\n{title}\n{frame}")
try:
    obs, info = env.reset(seed=seed)
    total = float(info.get("auto_reward", 0.0))
    done = bool(info.get("reset_terminal", False))
    show("after reset", obs)
    step_info = {}
    while not done:
        act = ppo.act(np.asarray(obs["stones"], dtype=np.float32).reshape(-1), {"context": obs["context"]})
        obs, rew, term, trunc, step_info = env.step(act)
        total += float(rew)
        done = bool(term or trunc)
        show(
            f"after learner shot={step_info.get('shot_num', -1)} "
            f"auto_shots={len(step_info.get('auto_shots', []))} "
            f"reward={float(rew):.3f}",
            obs
        )
    print("\n=== result ===")
    print(f"episode_return={total:.4f}")
    print(f"score_team0={step_info.get('score_team0', 0)} score_team1={step_info.get('score_team1', 0)}")
    print(f"score_diff_team0={step_info.get('score_diff_team0', 0)}")
    print(f"scoring_debug={step_info.get('scoring_debug', None)}")
finally:
    env.close()
