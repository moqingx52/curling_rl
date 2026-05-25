"""ctypes wrapper for DigitalCurling plugin_loader C API (bundle mode).

See DigitalCurling headers:
  - src/plugin-loader/include/digitalcurling/plugins/loader.h
  - src/plugin-api/include/digitalcurling/plugins/data_object.h
"""

from __future__ import annotations

import json
import os
from ctypes import (
    CDLL,
    POINTER,
    Structure,
    byref,
    c_bool,
    c_char_p,
    c_float,
    c_int,
    c_size_t,
    c_uint8,
    c_void_p,
    create_string_buffer,
)
from pathlib import Path
from typing import Any, Optional


# --- Error codes (data_object.h) ---
DIGITALCURLING_OK = 0
DIGITALCURLING_ERR_INSTANCE_NOT_FOUND = 13
DIGITALCURLING_ERR_BUFFER_NULLPTR = 21
DIGITALCURLING_ERR_INVALID_ARGUMENT = 22

# Simulate mode (data_object.h)
DIGITALCURLING_SIMULATE_MODE_FULL = 1 << 0
DIGITALCURLING_SIMULATE_MODE_OUT_STONE = 1 << 1
DIGITALCURLING_SIMULATE_MODE_COLLISION = 1 << 2


class DCLoaderError(RuntimeError):
    """Raised when a dc_loader_* call returns non-OK."""


class Uuid(Structure):
    _fields_ = [("bytes", c_uint8 * 16)]


class Vector2(Structure):
    _fields_ = [("x", c_float), ("y", c_float)]


class StoneSlot(Structure):
    _fields_ = [
        ("position", Vector2),
        ("angle", c_float),
        ("translational_velocity", Vector2),
        ("angular_velocity", c_float),
    ]


class StoneCoordinate(Structure):
    _fields_ = [("stones", StoneSlot * 16)]


class Shot(Structure):
    _fields_ = [
        ("translational_velocity", c_float),
        ("angular_velocity", c_float),
        ("release_angle", c_float),
    ]


def _default_library_path() -> Path:
    env = os.environ.get("DIGITALCURLING_PLUGIN_LOADER", "").strip()
    if env:
        return Path(env).resolve()
    # curling_rl/curling_rl -> repo curling -> sibling DigitalCurling build
    here = Path(__file__).resolve()
    repo_curling = here.parents[2]  # .../curling_rl
    root = repo_curling.parent
    candidate = (
        root
        / "DigitalCurling"
        / "build"
        / "linux-bundle"
        / "src"
        / "plugin-loader"
        / "libdigitalcurling_plugin_loader.so"
    )
    return candidate.resolve()


class DCLoaderSession:
    """Minimal session: one player + one simulator (bundle; no dc_loader_load_plugin)."""

    def __init__(self, library_path: Optional[str | Path] = None) -> None:
        path = Path(library_path) if library_path else _default_library_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"DigitalCurling plugin_loader not found: {path}. "
                "Build DigitalCurling (bundle) or set DIGITALCURLING_PLUGIN_LOADER."
            )
        self._lib = CDLL(str(path))
        self._bind()
        self._player_factory: Optional[Uuid] = None
        self._player_id: Optional[Uuid] = None
        self._sim_factory: Optional[Uuid] = None
        self._simulator_id: Optional[Uuid] = None

    def _bind(self) -> None:
        L = self._lib
        L.dc_loader_get_last_error_message.argtypes = [
            c_char_p,
            c_size_t,
            POINTER(c_size_t),
        ]
        L.dc_loader_get_last_error_message.restype = c_int

        L.dc_loader_create_player_factory.argtypes = [c_char_p, c_char_p, POINTER(Uuid)]
        L.dc_loader_create_player_factory.restype = c_int

        L.dc_loader_create_player.argtypes = [POINTER(Uuid), POINTER(Uuid)]
        L.dc_loader_create_player.restype = c_int

        L.dc_loader_player_play.argtypes = [POINTER(Uuid), POINTER(Shot), POINTER(Shot)]
        L.dc_loader_player_play.restype = c_int

        L.dc_loader_remove_player_instance.argtypes = [POINTER(Uuid)]
        L.dc_loader_remove_player_instance.restype = c_int

        L.dc_loader_create_simulator_factory.argtypes = [c_char_p, c_char_p, POINTER(Uuid)]
        L.dc_loader_create_simulator_factory.restype = c_int

        L.dc_loader_create_simulator.argtypes = [POINTER(Uuid), POINTER(Uuid)]
        L.dc_loader_create_simulator.restype = c_int

        L.dc_loader_simulator_set_stones.argtypes = [POINTER(Uuid), POINTER(StoneCoordinate)]
        L.dc_loader_simulator_set_stones.restype = c_int

        L.dc_loader_simulator_get_stones.argtypes = [POINTER(Uuid), POINTER(StoneCoordinate)]
        L.dc_loader_simulator_get_stones.restype = c_int

        L.dc_loader_simulator_simulate.argtypes = [POINTER(Uuid), c_int, c_float]
        L.dc_loader_simulator_simulate.restype = c_int

        L.dc_loader_simulator_step.argtypes = [POINTER(Uuid), c_int, c_float]
        L.dc_loader_simulator_step.restype = c_int

        L.dc_loader_simulator_get_collisions_snapshot.argtypes = [
            POINTER(Uuid),
            POINTER(c_void_p),
            POINTER(c_size_t),
        ]
        L.dc_loader_simulator_get_collisions_snapshot.restype = c_int

        L.dc_loader_snapshot_get_data.argtypes = [
            c_void_p,
            c_char_p,
            c_size_t,
            POINTER(c_size_t),
        ]
        L.dc_loader_snapshot_get_data.restype = c_int

        L.dc_loader_destroy_snapshot.argtypes = [c_void_p]
        L.dc_loader_destroy_snapshot.restype = c_int

        L.dc_loader_simulator_are_all_stones_stopped.argtypes = [POINTER(Uuid), POINTER(c_bool)]
        L.dc_loader_simulator_are_all_stones_stopped.restype = c_int

        L.dc_loader_remove_simulator_instance.argtypes = [POINTER(Uuid)]
        L.dc_loader_remove_simulator_instance.restype = c_int

    def _check(self, code: int, what: str) -> None:
        if code == DIGITALCURLING_OK:
            return
        msg = self._last_error_message()
        raise DCLoaderError(f"{what} failed (code={code}): {msg}")

    def _last_error_message(self) -> str:
        L = self._lib
        req = c_size_t(0)
        L.dc_loader_get_last_error_message(None, 0, byref(req))
        if req.value == 0:
            return ""
        buf = create_string_buffer(req.value)
        L.dc_loader_get_last_error_message(buf, req.value, byref(req))
        return buf.value.decode("utf-8", errors="replace")

    def create_player_factory(self, plugin_name: str, json_config: Optional[str]) -> Uuid:
        uid = Uuid()
        cfg = json_config.encode("utf-8") if json_config is not None else None
        self._check(
            self._lib.dc_loader_create_player_factory(
                plugin_name.encode("utf-8"),
                cfg,
                byref(uid),
            ),
            "dc_loader_create_player_factory",
        )
        return uid

    def create_player(self, factory_id: Uuid) -> Uuid:
        uid = Uuid()
        self._check(
            self._lib.dc_loader_create_player(byref(factory_id), byref(uid)),
            "dc_loader_create_player",
        )
        return uid

    def player_play(self, player_id: Uuid, shot: Shot) -> Shot:
        out = Shot()
        self._check(
            self._lib.dc_loader_player_play(byref(player_id), byref(shot), byref(out)),
            "dc_loader_player_play",
        )
        return out

    def create_simulator_factory(self, plugin_name: str, json_config: Optional[str]) -> Uuid:
        uid = Uuid()
        cfg = json_config.encode("utf-8") if json_config is not None else None
        self._check(
            self._lib.dc_loader_create_simulator_factory(
                plugin_name.encode("utf-8"),
                cfg,
                byref(uid),
            ),
            "dc_loader_create_simulator_factory",
        )
        return uid

    def create_simulator(self, factory_id: Uuid) -> Uuid:
        uid = Uuid()
        self._check(
            self._lib.dc_loader_create_simulator(byref(factory_id), byref(uid)),
            "dc_loader_create_simulator",
        )
        return uid

    def simulator_set_stones(self, simulator_id: Uuid, stones: StoneCoordinate) -> None:
        self._check(
            self._lib.dc_loader_simulator_set_stones(byref(simulator_id), byref(stones)),
            "dc_loader_simulator_set_stones",
        )

    def simulator_get_stones(self, simulator_id: Uuid) -> StoneCoordinate:
        stones = StoneCoordinate()
        self._check(
            self._lib.dc_loader_simulator_get_stones(byref(simulator_id), byref(stones)),
            "dc_loader_simulator_get_stones",
        )
        return stones

    def _snapshot_read_json(self, handle: c_void_p) -> str:
        required = c_size_t(0)
        self._check(
            self._lib.dc_loader_snapshot_get_data(handle, None, 0, byref(required)),
            "dc_loader_snapshot_get_data(size)",
        )
        if required.value == 0:
            return "[]"
        buf = create_string_buffer(required.value)
        self._check(
            self._lib.dc_loader_snapshot_get_data(handle, buf, required.value, byref(required)),
            "dc_loader_snapshot_get_data",
        )
        return buf.value.decode("utf-8", errors="replace")

    def simulator_get_collisions(self, simulator_id: Uuid) -> list[dict[str, Any]]:
        """Collisions from the simulator's most recent Step() (JSON array)."""
        handle = c_void_p()
        snapshot_size = c_size_t(0)
        self._check(
            self._lib.dc_loader_simulator_get_collisions_snapshot(
                byref(simulator_id),
                byref(handle),
                byref(snapshot_size),
            ),
            "dc_loader_simulator_get_collisions_snapshot",
        )
        if not handle.value:
            return []
        try:
            raw = self._snapshot_read_json(handle)
            data = json.loads(raw) if raw else []
            if not isinstance(data, list):
                raise DCLoaderError(f"collision snapshot is not a JSON array: {type(data)}")
            return data
        finally:
            self._check(
                self._lib.dc_loader_destroy_snapshot(handle),
                "dc_loader_destroy_snapshot",
            )

    def simulator_step(self, simulator_id: Uuid, frames: int, sheet_width: float) -> None:
        self._check(
            self._lib.dc_loader_simulator_step(
                byref(simulator_id),
                int(frames),
                float(sheet_width),
            ),
            "dc_loader_simulator_step",
        )

    def simulator_simulate_full(self, simulator_id: Uuid, sheet_width: float) -> list[dict[str, Any]]:
        """Run until all stones stop; return all per-frame engine collision events."""
        events: list[dict[str, Any]] = []
        while not self.simulator_all_stopped(simulator_id):
            self.simulator_step(simulator_id, 1, sheet_width)
            events.extend(self.simulator_get_collisions(simulator_id))
        return events

    def simulator_all_stopped(self, simulator_id: Uuid) -> bool:
        flag = c_bool()
        self._check(
            self._lib.dc_loader_simulator_are_all_stones_stopped(byref(simulator_id), byref(flag)),
            "dc_loader_simulator_are_all_stones_stopped",
        )
        return bool(flag.value)

    def remove_uuid(self, uid: Uuid, *, kind: str) -> None:
        if kind == "player":
            self._check(self._lib.dc_loader_remove_player_instance(byref(uid)), "dc_loader_remove_player_instance")
        else:
            self._check(self._lib.dc_loader_remove_simulator_instance(byref(uid)), "dc_loader_remove_simulator_instance")

    def setup_player(
        self,
        plugin_name: str = "identical",
        json_config: Optional[str] = None,
    ) -> None:
        self.close_player()
        self._player_factory = self.create_player_factory(plugin_name, json_config)
        self._player_id = self.create_player(self._player_factory)

    def setup_simulator(
        self,
        plugin_name: str = "fcv1",
        json_config: Optional[str] = None,
    ) -> None:
        self.close_simulator()
        self._sim_factory = self.create_simulator_factory(plugin_name, json_config)
        self._simulator_id = self.create_simulator(self._sim_factory)

    def close_player(self) -> None:
        if self._player_id is not None:
            self.remove_uuid(self._player_id, kind="player")
            self._player_id = None
        if self._player_factory is not None:
            self.remove_uuid(self._player_factory, kind="player")
            self._player_factory = None

    def close_simulator(self) -> None:
        if self._simulator_id is not None:
            self.remove_uuid(self._simulator_id, kind="simulator")
            self._simulator_id = None
        if self._sim_factory is not None:
            self.remove_uuid(self._sim_factory, kind="simulator")
            self._sim_factory = None

    def close(self) -> None:
        self.close_player()
        self.close_simulator()

    @property
    def player_id(self) -> Uuid:
        if self._player_id is None:
            raise RuntimeError("Player not initialized")
        return self._player_id

    @property
    def simulator_id(self) -> Uuid:
        if self._simulator_id is None:
            raise RuntimeError("Simulator not initialized")
        return self._simulator_id

    def __enter__(self) -> DCLoaderSession:
        return self

    def __exit__(self, *args) -> None:
        self.close()
