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

## 配置

见 [configs/env_default.yaml](configs/env_default.yaml)。可选 `robot.tee_greedy` 块控制朴素贪心机器人。覆盖 loader 路径：

`export DIGITALCURLING_PLUGIN_LOADER=/path/to/libdigitalcurling_plugin_loader.so`

**说明：** 默认值已映射到真实赛道坐标（`delivery=[2.375,10.61]`，`tee=[2.375,4.88]`）。`action_angle_low` / `action_angle_high` 须覆盖从出手点到 tee 的几何方位角（默认接近 `-pi/2` 弧度）。

### `configs/env_default.yaml` 关键字段

- `env.delivery_position`：世界坐标下的出手/起点。
- `env.tee_position`：世界坐标下大本营中心。
- `env.house_radii`：`[圆心, 2 英尺, 4 英尺, 6 英尺]` 半径（米）。
- `reward.outside_house_penalty`：最终石子落在 6 英尺外时的惩罚。
- `robot.tee_greedy.fixed_speed`：朴素机器人基线的固定出手速度（默认 `2.7`）。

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

## Configuration

See [configs/env_default.yaml](configs/env_default.yaml). Optional `robot.tee_greedy` block controls the greedy dumb robot. Override loader path:

`export DIGITALCURLING_PLUGIN_LOADER=/path/to/libdigitalcurling_plugin_loader.so`

**Note:** defaults are now mapped to realistic sheet coordinates (`delivery=[2.375,10.61]`, `tee=[2.375,4.88]`). `action_angle_low` / `action_angle_high` must include the geometric bearing from delivery to tee (default is near `-pi/2` rad).

### Key fields in `configs/env_default.yaml`

- `env.delivery_position`: release/start point in world coordinates.
- `env.tee_position`: house center in world coordinates.
- `env.house_radii`: `[button, 2ft, 4ft, 6ft]` radii in meters.
- `reward.outside_house_penalty`: penalty applied when final stone is outside 6ft.
- `robot.tee_greedy.fixed_speed`: fixed release speed for dumb robot baseline (`2.7` by default).
