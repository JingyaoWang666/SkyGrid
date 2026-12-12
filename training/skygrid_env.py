"""Standard-library client for the headless SkyGrid executable."""

import json
import math
import operator
import queue
import subprocess
import threading


POLICY_VERSION = 1
ENVIRONMENT_VERSION = 2
ENCODING_VERSION = 2
BOARD_WIDTH, BOARD_HEIGHT = 24, 14
MAX_TICKS = 1200
TEAM_LIMIT = CONTACT_SLOTS = 20
UNIT_MAX_HP = (4, 10, 12)
BASE_MAX_HP = 100
OBSTACLE_RADIUS = 7
MIRROR = (0, 1, 4, 3, 2, 5)
FEATURE_COUNT = 8 + 6 + (2 * OBSTACLE_RADIUS + 1) ** 2 + CONTACT_SLOTS * (8 + 6 + 6)
GLOBAL_STATE_COUNT = 1 + 6 + BOARD_WIDTH * BOARD_HEIGHT + 2 * TEAM_LIMIT * 8
_KINDS = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))


def _kind(kind):
    if type(kind) is not int or kind not in (0, 1, 2):
        raise ValueError("unknown unit kind")
    return _KINDS[kind]


def _unit_status(kind, hp, bomb):
    if (not 0 < hp <= UNIT_MAX_HP[kind] or bomb not in (0, 1)
            or (bomb and kind != 2)):
        raise ValueError("invalid unit HP or bomb status")
    return hp / UNIT_MAX_HP[kind], float(bomb)


def _base_hp(hp):
    if not 0 < hp <= BASE_MAX_HP:
        raise ValueError("invalid base HP for a decision frame")
    return hp / BASE_MAX_HP


def _position(pos, side):
    x, y = pos
    if not (type(x) is int and type(y) is int and 0 <= x < BOARD_WIDTH and 0 <= y < BOARD_HEIGHT):
        raise ValueError("position outside board")
    return (BOARD_WIDTH - 1 - x if side == "B" else x), y


def _check_masks(move, second, attack, kind, bomb):
    allowed_attacks = [1] + [int(kind == 1)] * 4 + [int(bomb)]
    if (len(move) != 5 or len(second) != 5 or len(attack) != 6 or not move[0]
            or any(x not in (0, 1) for x in move) or attack != allowed_attacks):
        raise ValueError("invalid move or attack mask")
    for legal, row in zip(move, second):
        if (len(row) != 5 or row[0] != legal or any(x not in (0, 1) for x in row)
                or ((not legal or kind != 0) and any(row[1:]))):
            raise ValueError("invalid conditional second move mask")


def encode(observation, side):
    """Return fixed-size features and action masks in the learner's coordinates."""
    if side not in ("A", "B"):
        raise ValueError("side must be A or B")
    mirrored = side == "B"
    kind, pos, hp, max_hp, bomb = observation["self"]
    unit_type = _kind(kind)
    sx, sy = _position(pos, side)
    if (max_hp != UNIT_MAX_HP[kind] or observation["max_ticks"] != MAX_TICKS
            or not 1 <= observation["tick"] <= MAX_TICKS):
        raise ValueError("invalid unit or decision tick")
    status = _unit_status(kind, hp, bomb)
    _check_masks(observation["move_mask"], observation["second_mask"],
                 observation["attack_mask"], kind, bomb)

    def relative(pos):
        x, y = _position(pos, side)
        return x - sx, y - sy

    def scaled(dx, dy):
        return dx / (BOARD_WIDTH - 1), dy / (BOARD_HEIGHT - 1)

    features = [*unit_type, *scaled(sx, sy), *status, observation["tick"] / MAX_TICKS]
    for key in ("own_base", "enemy_base"):
        pos, hp = observation[key]
        features.extend((*scaled(*relative(pos)), _base_hp(hp)))

    diameter = 2 * OBSTACLE_RADIUS + 1
    obstacles = [0.0] * (diameter * diameter)
    for pos in observation["obstacles"]:
        dx, dy = relative(pos)
        if abs(dx) + abs(dy) > OBSTACLE_RADIUS:
            raise ValueError("obstacle outside local grid")
        obstacles[(dy + OBSTACLE_RADIUS) * diameter + dx + OBSTACLE_RADIUS] = 1.0
    features.extend(obstacles)

    for key in ("allies", "enemies", "radio"):
        if len(observation[key]) > CONTACT_SLOTS:
            raise ValueError(f"{key} exceeds the V2 observation capacity")
        raw_size, width = (4, 8) if key == "allies" else (2, 6)
        contacts = []
        for contact in observation[key]:
            if len(contact) != raw_size:
                raise ValueError(f"invalid {key} contact")
            dx, dy = relative(contact[1])
            contacts.append((abs(dx) + abs(dy), dx, dy, contact[0], contact))
        for _, dx, dy, kind, contact in sorted(contacts):
            features.extend((1.0, *_kind(kind), *scaled(dx, dy)))
            if key == "allies":
                features.extend(_unit_status(kind, contact[2], contact[3]))
        features.extend([0.0] * (width * (CONTACT_SLOTS - len(contacts))))

    directions = MIRROR[:5] if mirrored else range(5)
    attacks = MIRROR if mirrored else range(6)
    return {
        "features": features,
        "move_mask": [observation["move_mask"][i] for i in directions],
        "second_mask": [[observation["second_mask"][i][j] for j in directions] for i in directions],
        "attack_mask": [observation["attack_mask"][i] for i in attacks],
    }


def _terrain(cells, side):
    if len(cells) != BOARD_WIDTH * BOARD_HEIGHT or any(x not in (0, 1) for x in cells):
        raise ValueError("invalid map terrain")
    if side == "B":
        cells = [cell for i in range(0, len(cells), BOARD_WIDTH)
                 for cell in reversed(cells[i:i + BOARD_WIDTH])]
    return list(map(float, cells))


def _global_state(state, tick, side, terrain):
    """Centralized critic input only. The actor continues to receive encode() above."""
    def absolute(pos):
        x, y = _position(pos, side)
        return x / (BOARD_WIDTH - 1), y / (BOARD_HEIGHT - 1)

    teams = (1, 0) if side == "B" else (0, 1)
    features = [tick / MAX_TICKS]
    for team in teams:
        pos, hp = state["bases"][team]
        features.extend((*absolute(pos), _base_hp(hp)))
    features.extend(terrain)
    groups = ([], [])
    for team, kind, pos, hp, bomb in state["units"]:
        if team not in (0, 1):
            raise ValueError("unknown team")
        groups[team].append((*absolute(pos), kind, hp, bomb))
    for team in teams:
        units = groups[team]
        if len(units) > TEAM_LIMIT:
            raise ValueError("too many units for global state")
        for x, y, kind, hp, bomb in sorted(units):
            features.extend((1., *_kind(kind), x, y, *_unit_status(kind, hp, bomb)))
        features.extend([0.] * (8 * (TEAM_LIMIT - len(units))))
    return features


def _read_lines(stream, replies):
    # A pipe cannot be polled with select() on Windows. Wake the caller on EOF too.
    try:
        for line in stream:
            replies.put(line)
    except (OSError, UnicodeError) as exc:
        replies.put(exc)
    finally:
        replies.put(None)


class SkyGridEnv:
    """One serialized client per process. Agent IDs are dictionary keys only."""

    def __init__(self, executable, *, include_global_state=False, timeout=30.0):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        self._timeout = timeout
        self._include_global = include_global_state
        self._closed = False
        self._decision_tick = None
        self._ids = set()
        self._episode = {}
        self._terrain = None
        self.side = "A"
        self._process = subprocess.Popen(
            [str(executable)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8",
        )
        self._replies = queue.SimpleQueue()
        self._reader = threading.Thread(target=_read_lines,
                                        args=(self._process.stdout, self._replies), daemon=True)
        self._reader.start()

    def _request(self, command):
        if self._closed:
            raise RuntimeError("SkyGrid environment is closed")
        try:
            self._process.stdin.write(command + "\n")
            self._process.stdin.flush()
            line = self._replies.get(timeout=self._timeout)
            if line is None:
                raise EOFError("SkyGrid process exited before sending a response")
            if isinstance(line, Exception):
                raise line
            result = json.loads(line)
            if not isinstance(result, dict):
                raise ValueError("expected a JSON object")
        except queue.Empty as exc:
            self.close()
            raise TimeoutError(f"SkyGrid did not respond within {self._timeout}s") from exc
        except (OSError, EOFError, ValueError) as exc:
            self.close()
            raise RuntimeError(f"SkyGrid communication failed: {exc}") from exc
        # Rejected commands do not advance the C++ world. The caller can retry.
        if "error" in result:
            raise ValueError(result["error"])
        if (result.get("policy_version"), result.get("environment_version")) != (
            POLICY_VERSION, ENVIRONMENT_VERSION,
        ):
            self.close()
            raise RuntimeError("SkyGrid version mismatch; rebuild skygrid_env for environment V2")
        return result

    def _decode(self, result, *, reset=False):
        try:
            if reset:
                expected = {
                    "board_size": [BOARD_WIDTH, BOARD_HEIGHT], "team_limit": TEAM_LIMIT,
                    "max_ticks": MAX_TICKS, "unit_max_hp": list(UNIT_MAX_HP),
                    "base_max_hp": BASE_MAX_HP, "map": self._episode["map"],
                }
                for key, value in expected.items():
                    if result[key] != value:
                        raise ValueError(f"{key} differs from the Python encoding")
                if self._include_global:
                    self._terrain = _terrain(result.pop("terrain"), self.side)
            tick, decision = result["tick"], result["decision_tick"]
            done = bool(result["terminated"] or result["truncated"])
            if (tick != (0 if reset else self._decision_tick)
                    or decision != (None if done else tick + 1)
                    or result["outcome"] not in (0, 1, 2, 3)
                    or done != (result["outcome"] != 0)
                    or (result["terminated"] and result["truncated"])
                    or (result["truncated"] and (tick != MAX_TICKS or result["outcome"] != 3))
                    or (not done and tick >= MAX_TICKS)
                    or not math.isfinite(result["reward"])):
                raise ValueError("inconsistent transition")
            raw = result.pop("observations")
            if len(raw) > TEAM_LIMIT or (done and raw):
                raise ValueError("invalid agent count")
            observations = {}
            for item in raw:
                agent_id = item["id"]
                if (item["tick"] != decision or type(agent_id) is not int
                        or agent_id <= 0 or agent_id in observations):
                    raise ValueError("invalid agent ID or decision tick")
                observations[agent_id] = encode(item, self.side)
            if self._include_global and not done:
                result["global_state"] = _global_state(
                    result["global_state"], decision, self.side, self._terrain)
            elif "global_state" in result or "terrain" in result:
                raise ValueError("unexpected centralized state")
        except (KeyError, TypeError, ValueError, IndexError, ArithmeticError) as exc:
            # Malformed replies may already have advanced the simulation.
            self.close()
            raise RuntimeError(f"invalid SkyGrid response: {exc}") from exc

        ids = set(observations)
        result.update(self._episode)
        result["new_agent_ids"] = sorted(ids - self._ids)
        result["ended_agent_ids"] = sorted(self._ids - ids)
        self._ids = ids
        self._decision_tick = decision
        return observations

    def reset(self, seed, side="A", opponent="rule", *, map_name="Canyon"):
        seed = operator.index(seed)
        if side not in ("A", "B") or not 0 <= seed <= 0xFFFFFFFF:
            raise ValueError("reset expects an unsigned 32-bit seed and side A or B")
        for name in (opponent, map_name):
            if not isinstance(name, str) or not name or any(ch.isspace() for ch in name):
                raise ValueError("opponent and map_name must be single identifiers")
        mode = "global" if self._include_global else "local"
        map_name = map_name.capitalize()
        command = f"reset {seed} {side} {opponent}"
        if self._include_global or map_name != "Canyon":
            command += f" {map_name} {mode}"
        result = self._request(command)
        self.side = side
        self._episode = {"seed": seed, "side": side, "opponent": opponent, "map": map_name,
                         "encoding_version": ENCODING_VERSION}
        self._ids.clear()
        return self._decode(result, reset=True), result

    def step(self, actions):
        """actions maps agent ID to (first move, second move, attack) in learner coordinates."""
        if self._closed:
            raise RuntimeError("SkyGrid environment is closed")
        if self._decision_tick is None:
            raise ValueError("reset is required before step")
        fields = ["step", str(len(actions))]
        for agent_id, (first, second, attack) in actions.items():
            agent_id = operator.index(agent_id)
            if agent_id not in self._ids:
                raise ValueError("unknown agent id")
            first, second, attack = map(operator.index, (first, second, attack))
            if not 0 <= first <= 4 or not 0 <= second <= 4 or not 0 <= attack <= 5:
                raise ValueError("action code out of range")
            if self.side == "B":
                first, second, attack = MIRROR[first], MIRROR[second], MIRROR[attack]
            fields.extend(map(str, (agent_id, first, second, attack)))
        result = self._request(" ".join(fields))
        observations = self._decode(result)
        return observations, result["reward"], bool(result["terminated"]), bool(result["truncated"]), result

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._process.stdin.close()
        except OSError:
            pass  # The child may have already disconnected.
        try:
            self._process.wait(timeout=min(self._timeout, 2.0))
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        finally:
            self._reader.join()
            self._process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
