# curling_rl

面向 [DigitalCurling](../DigitalCurling) 的 Python **Gymnasium** 环境与 **ctypes** 绑定，使用**内置**的 `libdigitalcurling_plugin_loader.so`（无需单独的 `.so` 插件）。

## 前置条件

- C++17 编译器、Git、网络（首次 CMake 配置会下载依赖）。
- **CMake**：上游改为 URL 拉取后，系统 CMake 3.22 即可；若沿用原版 DigitalCurling 预设，可用 `pip install 'cmake>=3.26'`。
- 构建产物（相对本仓库的默认路径）：

  `../DigitalCurling/build/linux-bundle/src/plugin-loader/libdigitalcurling_plugin_loader.so`

## DigitalCurling 仓库（本地构建调整）

本工作区在 `DigitalCurling/` 下包含少量 **CMake / FetchContent** 调整，以便：

- **CMake 3.20+** 可配置（Ubuntu 系统 3.22 可用）——已将 `cmake_minimum_required` 从 3.26 下调。
- 依赖通过**发布版 tarball（URL）**获取，而非 `git clone`，避免部分 CI / 沙箱环境下基于 git 的 FetchContent 不稳定。

若日后同步上游 DigitalCurling，可能需要重新应用或合并这些改动。

## 构建 Digital Curling（bundle + 测试）

```bash
cd curling_rl
./scripts/build_digitalcurling.sh
```

或手动执行：

```bash
cmake -S ../DigitalCurling -B ../DigitalCurling/build/linux-bundle \
  -DCMAKE_BUILD_TYPE=Release \
  -DDIGITALCURLING_BUNDLE_PLUGINS=ON \
  -DDIGITALCURLING_BUILD_TEST=ON \
  -DDIGITALCURLING_PLUGIN_LOADER_SHARED=ON
cmake --build ../DigitalCurling/build/linux-bundle -j$(nproc)
ctest --test-dir ../DigitalCurling/build/linux-bundle --output-on-failure -R PluginLoaderStatic
```

## 安装 Python 包

```bash
cd curling_rl
pip install -e .
# 可选：PPO 训练
pip install -e ".[train]"
```

## 验证 loader 与 Gym

```bash
cd curling_rl
pip install -e .
export DIGITALCURLING_PLUGIN_LOADER="$(pwd)/../DigitalCurling/build/linux-bundle/src/plugin-loader/libdigitalcurling_plugin_loader.so"
python scripts/smoke_rollout.py
pip install -e ".[train]"   # PyTorch + SB3（体积较大）；可选
python scripts/train_ppo_baseline.py
```

## 环境

`curling_rl.envs:CurlingMiniEnv` —— 极简单发物理 MDP：一颗石，模拟至静止，对大本营（tee）的稠密奖励（可配置）。适合在完整比赛规则之前做流水线冒烟与 RL 原型。

### 接口与规则更新（真实冰面语义重构）

环境已重构，在保持高层 Gym API 不变的前提下对齐真实冰壶赛道语义。

- **动作接口（未变）**：`Box(3)` = `(平移速度, 角速度, 出手角度)`。
- **观测接口（形状未变）**：`(64,)`，由 16 颗石 × `(px, py, vx, vy)` 展平。
- **坐标约定（已更新）**：
  - 配置默认使用**真实赛道坐标**：
    - `delivery_position = [2.375, 10.61]`
    - `tee_position = [2.375, 4.88]`
  - 内部模拟器仍以 tee 为中心坐标运行。`CurlingMiniEnv` 负责世界坐标 ↔ 模拟器坐标的转换，观测与奖励返回世界坐标。
- **大本营 / 得分几何（新配置项）**：
  - `env.house_radii = [0.15, 0.61, 1.22, 1.83]`（圆心、2 英尺、4 英尺、6 英尺）。
- **奖励规则更新**：
  - 仅**在大本营内**的石子（`distance_to_tee <= 1.83`）视为有效得分相关。
  - 大本营外落点通过 `reward.outside_house_penalty` 惩罚。
  - 大本营内按圈层（圆心/2ft/4ft/6ft）给予分层 shaping 奖励。
  - 仍保留速度正则（`reward.velocity_penalty`）。
- **奖励 info 字段（已更新）**：
  - `info["reward_components"]` 现包含：
    - `distance_to_tee`
    - `in_house`
    - `ring_bonus`
    - `dense_to_tee`
    - `velocity_penalty`
    - `off_sheet_penalty`

## 机器人策略（`curling_rl/robot/`）

基于规则与（后续）学习式策略位于 [`curling_rl/curling_rl/robot/`](curling_rl/curling_rl/robot/)。

- **`TeeGreedyPolicy`**（[`curling_rl/curling_rl/robot/tee_greedy.py`](curling_rl/curling_rl/robot/tee_greedy.py)）：零训练的「朴素」机器人——从 `delivery_position` 指向 `tee_position` 的固定速度（速度上下限中点或 `robot.tee_greedy.fixed_speed`），`omega` 来自配置，可选 `angle_jitter_std`。使用与环境相同的 YAML，几何保持一致。

- **`DemoRobotPolicy`**（[`curling_rl/curling_rl/robot/demo_robot_policy.py`](curling_rl/curling_rl/robot/demo_robot_policy.py)）：由 [`demo_robot/main.py`](curling_rl/demo_robot/main.py) 中 `get_bestshot` 抽出的无 Socket 版本，用于 `CurlingGameEnv` 与 `APIRulePolicy` 等对打验证。

```bash
cd curling_rl
export DIGITALCURLING_PLUGIN_LOADER="$(pwd)/../DigitalCurling/build/linux-bundle/src/plugin-loader/libdigitalcurling_plugin_loader.so"
python scripts/verify_demo_robot_game.py --config configs/game_default.yaml --episodes 20 --learner demo
python scripts/verify_demo_vs_ppo.py --ppo-model artifacts/phase1_ppo_api.zip --learner demo --episodes 30
```

**评估指标**（每局结束后，来自 `info["reward_components"]["distance_to_tee"]`）：

- **主指标**：停石到 tee 的距离均值与 p90（米）；越小越好。
- **次指标**：回合回报均值（在 `baseline_reward` 设定下应与距离相关）。

```bash
cd curling_rl
export DIGITALCURLING_PLUGIN_LOADER="$(pwd)/../DigitalCurling/build/linux-bundle/src/plugin-loader/libdigitalcurling_plugin_loader.so"
python scripts/eval_robot_policy.py --config configs/env_default.yaml --episodes 200
```

### 可选短时 PPO（对比贪心基线）

需 `pip install -e ".[train]"`。在同一环境 YAML 上训练 PPO，并打印贪心 vs PPO 距离统计。

```bash
python scripts/train_tee_dummy_ppo.py --config configs/train_tee_dummy.yaml
```

[`configs/train_tee_dummy.yaml`](configs/train_tee_dummy.yaml) 通过 `env_config_path` 指向环境设置，并包含较小的 `ppo` / `eval` 配置块。

## 如何开始智能体训练

按目标选一条路径即可；两条路径共用同一套 DigitalCurling loader 与 `Box(3)` 出手动作。

### 1. 一次性准备

1. 按上文「构建 Digital Curling」生成 `libdigitalcurling_plugin_loader.so`。
2. 安装训练依赖（PyTorch + Stable-Baselines3，体积较大）：

   ```bash
   cd curling_rl
   pip install -e ".[train]"
   ```

3. 每个新终端建议设置 loader（路径按你的构建目录调整）：

   ```bash
   export DIGITALCURLING_PLUGIN_LOADER="$(pwd)/../DigitalCurling/build/linux-bundle/src/plugin-loader/libdigitalcurling_plugin_loader.so"
   ```

4. **对抗 / API 规则对手**：`APIRulePolicy` 通过 `APITacticAdapter` 加载仓库根目录下的 [`API`](../API) 战术库（默认 `core.strategy_library_copy`）。若 `import` 失败，请从包含 `API/` 的仓库根目录运行脚本，或检查 `curling_rl` 与 `API` 的相对位置是否与默认一致。

### 2. 路径 A：单发环境（`CurlingMiniEnv`）

适合先跑通物理与 PPO 管线，再进整局。

| 步骤 | 命令 |
|------|------|
| 冒烟 | `python scripts/smoke_rollout.py` |
| 短时 PPO（并与 TeeGreedy 对比距离） | `python scripts/train_tee_dummy_ppo.py --config configs/train_tee_dummy.yaml` |

环境与奖励由 [`configs/train_tee_dummy.yaml`](configs/train_tee_dummy.yaml) 中的 `env_config_path`（默认 [`configs/env_default.yaml`](configs/env_default.yaml)）控制。可选在 `reward` 中设置 `name: mini_baseline` 走注册表（见 `curling_rl.rewards.reward_registry`）。

### 3. 路径 B：一局 16 投 vs 固定 API 对手（`CurlingGameEnv`，Phase 1）

环境在 `step` 内自动执行对手回合，PPO 始终只决策「学习方」出手；语义见下文英文 README 中 *Single-side training semantics*，或代码 `CurlingGameEnv`。

| 步骤 | 命令 |
|------|------|
| 跑满一局（冒烟） | `python scripts/smoke_game_rollout.py --config configs/game_default.yaml` |
| 图形冰面可视化（matplotlib，需 `pip install -e ".[viz]"`） | `python scripts/viz_game.py --config configs/game_default.yaml --learner tee_greedy` |
| 基线对比（Random / TeeGreedy / API vs API） | `python scripts/eval_game_policies.py --config configs/game_default.yaml --episodes 50` |
| Demo 简单策略 vs API | `python scripts/verify_demo_robot_game.py --config configs/game_default.yaml --episodes 20 --learner demo` |
| **Demo vs 已训 PPO** | `python scripts/verify_demo_vs_ppo.py --ppo-model artifacts/phase1_ppo_api.zip --learner demo --episodes 30` |
| **单元测试：PPO vs Demo 百局** | `pip install -e ".[train]"` 后：`python -m unittest tests.test_ppo_vs_demo_league -v`（缺 zip 或 loader 会自动 skip；可用 `PPO_VS_DEMO_EPISODES=10` 快速试） |
| **开始 PPO 训练** | `python scripts/train_phase1_vs_api.py --config configs/train_phase1_vs_api.yaml` |

训练脚本内部使用 [`FlattenGameObservation`](curling_rl/curling_rl/envs/wrappers.py) 将 `{"stones","context"}` 压平后交给 SB3。常用可调项见 [`configs/train_phase1_vs_api.yaml`](configs/train_phase1_vs_api.yaml)：`env_config_path`（默认 [`configs/game_default.yaml`](configs/game_default.yaml)）、`ppo.total_timesteps`、`eval.episodes`；可选 `eval.rollout_log_path` 输出每投 JSONL。默认模型保存路径为 `artifacts/phase1_ppo_api.zip`，可用 `python scripts/train_phase1_vs_api.py --save /path/to/model.zip` 覆盖。

**局末计分诊断**：当 `terminated=True` 时，最后一投的 `info["scoring_debug"]` 会给出 `reason`（如 `no_stones_in_house`、`tie_nearest_stone`、`team0_nearest_wins` 等）、双方营内球数、最近球到 tee 的距离等；`evaluate_matches` 返回的 `MatchEvalSummary.scoring_reason_counts` 汇总各局原因，`scoring_debug_last` 为最后一局的明细。用于解释 `win_rate` / `mean_score_diff` 与 shaping 回报不一致的情况。

### 4. 调大实验规模时

在 `train_phase1_vs_api.yaml` 中增大 `ppo.total_timesteps` 与 `eval.episodes`；对局规则与 hammer 等见 [`configs/game_default.yaml`](configs/game_default.yaml) 中 `env` 段。

## 配置

见 [configs/env_default.yaml](configs/env_default.yaml)。可选 `robot.tee_greedy` 块控制朴素贪心机器人。覆盖 loader 路径：

`export DIGITALCURLING_PLUGIN_LOADER=/path/to/libdigitalcurling_plugin_loader.so`

**说明：** 默认值已映射到真实赛道坐标（`delivery=[2.375,10.61]`，`tee=[2.375,4.88]`），并通过 `env.sim_tee_y` + `env.sim_delivery_y`（默认 `38.405`/`42.063`）做 world<->sim 的 Y 仿射对齐。`action_angle_low` / `action_angle_high` 须覆盖从出手点到 tee 的几何方位角（默认接近 `-pi/2` 弧度）。

### `configs/env_default.yaml` 关键字段

- `env.delivery_position`：世界坐标下的出手/起点。
- `env.tee_position`：世界坐标下大本营中心。
- `env.sim_tee_y`：模拟器坐标系中的 tee y（Y 仿射锚点 1）。
- `env.sim_delivery_y`：模拟器坐标系中的 delivery/hack y（Y 仿射锚点 2）。
- `env.api_velocity_scale`：对 API/规则策略输出速度的统一缩放（默认 `0.52`）。
- `env.house_radii`：`[圆心, 2 英尺, 4 英尺, 6 英尺]` 半径（米）。
- `reward.outside_house_penalty`：最终石子落在 6 英尺外时的惩罚。
- `robot.tee_greedy.fixed_speed`：朴素机器人基线的固定出手速度（默认 `1.4`）。

---

# curling_rl (English)

Python **Gymnasium** environment and **ctypes** bindings for [DigitalCurling](../DigitalCurling) using the **bundled** `libdigitalcurling_plugin_loader.so` (no separate `.so` plugins).

## Prerequisites

- C++17 compiler, Git, network (first CMake configure downloads dependencies).
- **CMake**: system CMake 3.22 works after upstream FetchContent was switched to URL downloads; for original DigitalCurling presets you can use `pip install 'cmake>=3.26'`.
- Built artifact (default relative to this repo):

  `../DigitalCurling/build/linux-bundle/src/plugin-loader/libdigitalcurling_plugin_loader.so`

## DigitalCurling repo (local build fixes)

This workspace includes small **CMake / FetchContent** adjustments under `DigitalCurling/` so that:

- **CMake 3.20+** can configure (system Ubuntu 3.22 works) — `cmake_minimum_required` was lowered from 3.26.
- Dependencies are fetched via **release tarballs (URL)** instead of `git clone`, which avoids fragile git-based FetchContent in some CI / sandbox setups.

If you sync upstream DigitalCurling later, you may need to re-apply or reconcile these changes.

## Build Digital Curling (bundle + tests)

```bash
cd curling_rl
./scripts/build_digitalcurling.sh
```

Or manually:

```bash
cmake -S ../DigitalCurling -B ../DigitalCurling/build/linux-bundle \
  -DCMAKE_BUILD_TYPE=Release \
  -DDIGITALCURLING_BUNDLE_PLUGINS=ON \
  -DDIGITALCURLING_BUILD_TEST=ON \
  -DDIGITALCURLING_PLUGIN_LOADER_SHARED=ON
cmake --build ../DigitalCurling/build/linux-bundle -j$(nproc)
ctest --test-dir ../DigitalCurling/build/linux-bundle --output-on-failure -R PluginLoaderStatic
```

## Install Python package

```bash
cd curling_rl
pip install -e .
# optional PPO training
pip install -e ".[train]"
```

## Verify loader + Gym

```bash
cd curling_rl
pip install -e .
export DIGITALCURLING_PLUGIN_LOADER="$(pwd)/../DigitalCurling/build/linux-bundle/src/plugin-loader/libdigitalcurling_plugin_loader.so"
python scripts/smoke_rollout.py
pip install -e ".[train]"   # PyTorch + SB3 (large); optional
python scripts/train_ppo_baseline.py
```

## Environment

`curling_rl.envs:CurlingMiniEnv` — minimal single-shot physics MDP: one stone, simulate until rest, dense reward toward tee (configurable). Suitable for pipeline smoke tests and RL prototyping before full match rules.

`curling_rl.envs:CurlingGameEnv` — one-end (16-shot) alternating game env with optional built-in opponent policy. It keeps the same 3D action semantics but returns a dict observation:

- `stones`: shape `(16, 4)` from all stone states.
- `context`: shape `(7,)` with shot progress, team turn, hammer, score proxy, and house occupancy counts.

### Single-side training semantics (Phase 1)

`CurlingGameEnv` supports `opponent_policy` + `learner_team` directly in env constructor.

- `step(action)` applies the learner shot.
- If the next shot belongs to the opponent, the env auto-plays opponent turns internally until control returns to learner (or episode ends).
- Returned reward is the learner-perspective sum over learner shot + internal opponent shots.

This keeps PPO rollouts aligned with one-agent control and avoids writing custom external turn loops for the fixed API opponent phase.

### Updated interfaces and rules (real-sheet refactor)

The environment was refactored to align with real curling sheet semantics while keeping the same high-level Gym API.

- **Action interface (unchanged)**: `Box(3)` = `(translational_velocity, angular_velocity, release_angle)`.
- **Observation interface (unchanged shape)**: `(64,)` flattened from 16 stones x `(px, py, vx, vy)`.
- **Coordinate convention (updated)**:
  - Config now uses **real-sheet coordinates** by default:
    - `delivery_position = [2.375, 10.61]`
    - `tee_position = [2.375, 4.88]`
  - Internally, the simulator still runs in its tee-centered frame. `CurlingMiniEnv` now performs world<->sim coordinate conversion, and returns observations/reward in world coordinates.
- **House/scoring geometry (new config fields)**:
  - `env.house_radii = [0.15, 0.61, 1.22, 1.83]` (button, 2ft, 4ft, 6ft).
- **Reward rule update**:
  - Only stones **in the house** (`distance_to_tee <= 1.83`) are treated as valid scorers.
  - Outside-house shots are penalized via `reward.outside_house_penalty`.
  - Inside house receives layered ring shaping bonus (button/2ft/4ft/6ft).
  - Velocity regularization remains (`reward.velocity_penalty`).
- **Reward info fields (updated)**:
  - `info["reward_components"]` now includes:
    - `distance_to_tee`
    - `in_house`
    - `ring_bonus`
    - `dense_to_tee`
    - `velocity_penalty`
    - `off_sheet_penalty`

## Robot policies (`curling_rl/robot/`)

Rule-based and (later) learned strategies live under [`curling_rl/curling_rl/robot/`](curling_rl/curling_rl/robot/).

- **`TeeGreedyPolicy`** ([`curling_rl/curling_rl/robot/tee_greedy.py`](curling_rl/curling_rl/robot/tee_greedy.py)): zero-training “dumb” robot — aims from `delivery_position` toward `tee_position` with fixed speed (midpoint of velocity bounds or `robot.tee_greedy.fixed_speed`), `omega` from config, optional `angle_jitter_std`. Uses the same YAML as the env so geometry stays consistent.
- **`DemoRobotPolicy`** ([`curling_rl/curling_rl/robot/demo_robot_policy.py`](curling_rl/curling_rl/robot/demo_robot_policy.py)): socket-free port of `get_bestshot` from [`demo_robot/main.py`](curling_rl/demo_robot/main.py) for `CurlingGameEnv` matchups vs `APIRulePolicy` / PPO.

```bash
python scripts/verify_demo_robot_game.py --config configs/game_default.yaml --episodes 20 --learner demo
# 与 train_phase1_vs_api 保存的 PPO 对打（默认 artifacts/phase1_ppo_api.zip）
python scripts/verify_demo_vs_ppo.py --learner demo --episodes 30
python scripts/verify_demo_vs_ppo.py --learner ppo --episodes 30
```

- **`APIRulePolicy`** ([`curling_rl/curling_rl/robot/api_rule_policy.py`](curling_rl/curling_rl/robot/api_rule_policy.py)): tactical API-based priority policy (`double_hit_*`, `take_out`, `freeze`, `defense`, `occupy`, fallback `middle_in_center`) for fixed-opponent training and league eval.

**Evaluation metrics** (after each episode, from `info["reward_components"]["distance_to_tee"]`):

- **Primary**: mean and p90 distance of the stopped stone to the tee (meters); lower is better.
- **Secondary**: mean episode return (should correlate with distance given `baseline_reward`).

```bash
cd curling_rl
export DIGITALCURLING_PLUGIN_LOADER="$(pwd)/../DigitalCurling/build/linux-bundle/src/plugin-loader/libdigitalcurling_plugin_loader.so"
python scripts/eval_robot_policy.py --config configs/env_default.yaml --episodes 200
```

### Optional short PPO (vs greedy baseline)

Requires `pip install -e ".[train]"`. Trains PPO on the same env YAML, then prints greedy vs PPO distance stats.

```bash
python scripts/train_tee_dummy_ppo.py --config configs/train_tee_dummy.yaml
```

[`configs/train_tee_dummy.yaml`](configs/train_tee_dummy.yaml) points at `env_config_path` for env settings and holds small `ppo` / `eval` blocks.

## How to start agent training

Pick one track; both use the same DigitalCurling loader and `Box(3)` shot actions.

### 1. One-time setup

1. Build Digital Curling so `libdigitalcurling_plugin_loader.so` exists (see above).
2. Install training extras (PyTorch + Stable-Baselines3; large download):

   ```bash
   cd curling_rl
   pip install -e ".[train]"
   ```

3. In each new shell, point at your loader (adjust path if your build dir differs):

   ```bash
   export DIGITALCURLING_PLUGIN_LOADER="$(pwd)/../DigitalCurling/build/linux-bundle/src/plugin-loader/libdigitalcurling_plugin_loader.so"
   ```

4. **Adversarial / API opponent**: `APIRulePolicy` loads the tactical library under [`../API`](../API) via `APITacticAdapter` (default module `core.strategy_library_copy`). If imports fail, run scripts from the repo root that contains `API/`, or fix the relative layout.

### 2. Track A: single-shot `CurlingMiniEnv`

Good for smoke tests and a first PPO baseline before full ends.

| Step | Command |
|------|---------|
| Smoke | `python scripts/smoke_rollout.py` |
| Short PPO (+ distance stats vs TeeGreedy) | `python scripts/train_tee_dummy_ppo.py --config configs/train_tee_dummy.yaml` |

Env + reward are driven by `env_config_path` inside [`configs/train_tee_dummy.yaml`](configs/train_tee_dummy.yaml) (default [`configs/env_default.yaml`](configs/env_default.yaml)). You may set `reward.name: mini_baseline` in YAML to use the reward registry (`curling_rl.rewards.reward_registry`).

### 3. Track B: 16-shot end vs fixed `APIRulePolicy` (`CurlingGameEnv`, Phase 1)

The env auto-plays opponent turns inside `step` so PPO only ever chooses the learner’s shots (see *Single-side training semantics* above).

| Step | Command |
|------|---------|
| Smoke one full end | `python scripts/smoke_game_rollout.py --config configs/game_default.yaml` |
| Baseline league (Random / TeeGreedy / API vs API) | `python scripts/eval_game_policies.py --config configs/game_default.yaml --episodes 50` |
| Demo simple policy vs API | `python scripts/verify_demo_robot_game.py --config configs/game_default.yaml --episodes 20 --learner demo` |
| **Demo vs trained PPO** | `python scripts/verify_demo_vs_ppo.py --ppo-model artifacts/phase1_ppo_api.zip --learner demo --episodes 30` |
| **Unit test: PPO vs Demo (100 ends)** | After `pip install -e ".[train]"`: `python -m unittest tests.test_ppo_vs_demo_league -v` (skips if zip/loader missing; set `PPO_VS_DEMO_EPISODES=10` for a quick run) |
| **Start PPO training** | `python scripts/train_phase1_vs_api.py --config configs/train_phase1_vs_api.yaml` |

`train_phase1_vs_api.py` wraps the env with [`FlattenGameObservation`](curling_rl/curling_rl/envs/wrappers.py) for SB3. Tune [`configs/train_phase1_vs_api.yaml`](configs/train_phase1_vs_api.yaml): `env_config_path` (default [`configs/game_default.yaml`](configs/game_default.yaml)), `ppo.total_timesteps`, `eval.episodes`; optional `eval.rollout_log_path` for JSONL per shot. Default checkpoint path is `artifacts/phase1_ppo_api.zip` (override with `--save /path/to/model.zip`).

**End scoring debug**: on the terminal step, `info["scoring_debug"]` includes `reason` (e.g. `no_stones_in_house`, `tie_nearest_stone`, `team0_nearest_wins`), in-house counts, and closest-stone distances to the tee. `evaluate_matches` fills `MatchEvalSummary.scoring_reason_counts` across episodes and `scoring_debug_last` for the final episode—useful when `win_rate` stays at 0 while returns stay positive.

### 4. Scaling up

Increase `ppo.total_timesteps` and `eval.episodes` in `train_phase1_vs_api.yaml`. End rules and hammer live under the `env` block in [`configs/game_default.yaml`](configs/game_default.yaml).

## Configuration

See [configs/env_default.yaml](configs/env_default.yaml). Optional `robot.tee_greedy` block controls the greedy dumb robot. Override loader path:

`export DIGITALCURLING_PLUGIN_LOADER=/path/to/libdigitalcurling_plugin_loader.so`

**Note:** defaults are mapped to realistic sheet coordinates (`delivery=[2.375,10.61]`, `tee=[2.375,4.88]`) and aligned to simulator y with `env.sim_tee_y` + `env.sim_delivery_y` (default `38.405` / `42.063`) via an affine transform. `action_angle_low` / `action_angle_high` must include the geometric bearing from delivery to tee (default is near `-pi/2` rad).

### Key fields in `configs/env_default.yaml`

- `env.delivery_position`: release/start point in world coordinates.
- `env.tee_position`: house center in world coordinates.
- `env.sim_tee_y`: tee y in simulator coordinates (affine anchor 1).
- `env.sim_delivery_y`: delivery/hack y in simulator coordinates (affine anchor 2).
- `env.api_velocity_scale`: global velocity scale for API/rule outputs (`0.52` by default).
- `env.house_radii`: `[button, 2ft, 4ft, 6ft]` radii in meters.
- `reward.outside_house_penalty`: penalty applied when final stone is outside 6ft.
- `robot.tee_greedy.fixed_speed`: fixed release speed for dumb robot baseline (`1.4` by default).
