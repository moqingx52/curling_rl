# curling_rl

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
