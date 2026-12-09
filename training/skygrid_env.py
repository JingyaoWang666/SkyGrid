"""Standard-library client for the headless SkyGrid executable."""

import json
import operator
import subprocess


POLICY_VERSION = 1
ENVIRONMENT_VERSION = 1
BOARD_WIDTH, BOARD_HEIGHT = 24, 14
CONTACT_SLOTS = 16
OBSTACLE_RADIUS = 7
MIRROR = (0, 1, 4, 3, 2, 5)
FEATURE_COUNT = 559


def encode(observation, side):
    """Return fixed-size features and action masks in the learner's coordinates."""
    mirrored = side == "B"
    sx, sy = observation["self"][1]

    def relative(pos):
        dx, dy = pos[0] - sx, pos[1] - sy
        return (-dx if mirrored else dx), dy

    def scaled(pos):
        dx, dy = relative(pos)
        return dx / (BOARD_WIDTH - 1), dy / (BOARD_HEIGHT - 1)

    def one_hot(kind):
        return [float(index == kind) for index in range(3)]

    kind, _, hp, max_hp, bomb = observation["self"]
    own_x = BOARD_WIDTH - 1 - sx if mirrored else sx
    features = one_hot(kind) + [
        own_x / (BOARD_WIDTH - 1), sy / (BOARD_HEIGHT - 1), hp / max_hp,
        float(bomb), observation["tick"] / observation["max_ticks"],
    ]
    for key in ("own_base", "enemy_base"):
        pos, hp = observation[key]
        features.extend((*scaled(pos), hp / 100))

    diameter = 2 * OBSTACLE_RADIUS + 1
    obstacles = [0.0] * (diameter * diameter)
    for pos in observation["obstacles"]:
        dx, dy = relative(pos)
        obstacles[(dy + OBSTACLE_RADIUS) * diameter + dx + OBSTACLE_RADIUS] = 1.0
    features.extend(obstacles)

    for key in ("allies", "enemies", "radio"):
        contacts = sorted(observation[key], key=lambda entry: (
            sum(abs(axis) for axis in relative(entry[1])), *relative(entry[1]), entry[0],
        ))
        if len(contacts) > CONTACT_SLOTS:
            raise ValueError(f"{key} exceeds the V1 observation capacity")
        width = 8 if key == "allies" else 6
        for contact in contacts:
            kind, pos, *extra = contact
            features.extend((1.0, *one_hot(kind), *scaled(pos)))
            if extra:
                features.extend((extra[0] / (4, 10, 12)[kind], float(extra[1])))
        features.extend([0.0] * (width * (CONTACT_SLOTS - len(contacts))))

    directions = MIRROR[:5] if mirrored else range(5)
    attacks = MIRROR if mirrored else range(6)
    return {
        "features": features,
        "move_mask": [observation["move_mask"][i] for i in directions],
        "second_mask": [[observation["second_mask"][i][j] for j in directions] for i in directions],
        "attack_mask": [observation["attack_mask"][i] for i in attacks],
    }


class SkyGridEnv:
    """One process per environment. Agent IDs are dictionary keys only."""

    def __init__(self, executable):
        self._process = subprocess.Popen(
            [str(executable)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8",
        )
        self.side = "A"

    def _request(self, command):
        self._process.stdin.write(command + "\n")
        self._process.stdin.flush()
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError("SkyGrid process exited while waiting for a response")
        result = json.loads(line)
        if "error" in result:
            raise ValueError(result["error"])
        if (result["policy_version"], result["environment_version"]) != (
            POLICY_VERSION, ENVIRONMENT_VERSION,
        ):
            raise RuntimeError("SkyGrid version mismatch")
        return result

    def _observations(self, result):
        return {item["id"]: encode(item, self.side) for item in result.pop("observations")}

    def reset(self, seed, side="A", opponent="rule"):
        seed = operator.index(seed)
        if side not in ("A", "B") or not 0 <= seed <= 0xFFFFFFFF:
            raise ValueError("reset expects an unsigned 32-bit seed and side A or B")
        if not opponent or any(ch.isspace() for ch in opponent):
            raise ValueError("opponent must be a single policy identifier")
        result = self._request(f"reset {seed} {side} {opponent}")
        self.side = side
        return self._observations(result), result

    def step(self, actions):
        """actions maps agent ID to (first move, second move, attack) in learner coordinates."""
        fields = ["step", str(len(actions))]
        for agent_id, (first, second, attack) in actions.items():
            first, second, attack = map(operator.index, (first, second, attack))
            if not 0 <= first <= 4 or not 0 <= second <= 4 or not 0 <= attack <= 5:
                raise ValueError("action code out of range")
            if self.side == "B":
                first, second, attack = MIRROR[first], MIRROR[second], MIRROR[attack]
            fields.extend(map(str, (operator.index(agent_id), first, second, attack)))
        result = self._request(" ".join(fields))
        observations = self._observations(result)
        return observations, result["reward"], bool(result["terminated"]), bool(result["truncated"]), result

    def close(self):
        if self._process.stdin.closed:
            return
        self._process.stdin.close()
        try:
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        finally:
            self._process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
