"""Exercise the actual C++ child, including optimized builds, without third-party packages."""

import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from skygrid_env import FEATURE_COUNT, GLOBAL_STATE_COUNT, MAX_TICKS, SkyGridEnv, encode


EXE = None


def position(observation):
    features = observation["features"]
    return round(features[3] * 23), round(features[4] * 13)


def gather(observation):
    # Keep the spawn column clear and concentrate the team near the board midline.
    x, y = position(observation)
    if y < 6 and observation["move_mask"][3]:
        return 3
    if y > 7 and observation["move_mask"][1]:
        return 1
    return 2 if x < 4 and observation["move_mask"][2] else 0


class ClientTests(unittest.TestCase):
    def setUp(self):
        if EXE is None:
            self.skipTest("run this script with the path to skygrid_env, or use CTest")

    def test_capacity_and_real_timeout(self):
        with SkyGridEnv(EXE, include_global_state=True) as env:
            for side in "AB":
                obs, info = env.reset(0, side, "collaborative")
                self.assertEqual(info["new_agent_ids"], sorted(obs))
                most_allies = 0
                for tick in range(1, MAX_TICKS + 1):
                    self.assertEqual(info["decision_tick"], tick)
                    previous = set(obs)
                    actions = {}
                    if tick <= 140:
                        for agent, o in obs.items():
                            self.assertEqual(len(o["features"]), 639)
                            most_allies = max(most_allies, sum(o["features"][239:399:8]))
                            actions[agent] = (gather(o), 0, 0)
                    obs, reward, terminated, truncated, info = env.step(actions)
                    self.assertEqual(info["tick"], tick)
                    self.assertFalse(terminated)
                    self.assertEqual(truncated, tick == MAX_TICKS)
                    self.assertEqual(reward, 0)
                    self.assertEqual(info["new_agent_ids"], sorted(set(obs) - previous))
                    self.assertEqual(info["ended_agent_ids"], sorted(previous - set(obs)))
                self.assertGreater(most_allies, 16)
                self.assertEqual(len(previous), 20)
                self.assertFalse(obs)
                self.assertIsNone(info["decision_tick"])
                self.assertNotIn("global_state", info)
                with self.assertRaises(ValueError):
                    env.step({})

    def test_maps_global_state_and_actor_isolation(self):
        with SkyGridEnv(EXE) as local, SkyGridEnv(EXE, include_global_state=True) as central:
            for name, walls in [("Canyon", 28), ("Plains", 4), ("Mountains", 68)]:
                mirrored = None
                for side in "AB":
                    obs, info = local.reset(42, side, map_name=name)
                    agents, extra = central.reset(42, side, map_name=name.lower())
                    for tick in range(1, 13):
                        self.assertEqual(agents, obs)
                        state = extra.pop("global_state")
                        self.assertEqual(extra, info)
                        self.assertEqual(info["map"], name)
                        self.assertEqual(len(state), GLOBAL_STATE_COUNT)
                        self.assertEqual(len(state), 663)
                        self.assertEqual(state[:7], [tick/1200, 0, 7/13, 1, 1, 7/13, 1])
                        self.assertEqual(sum(state[7:343]), walls)
                        if side == "A":
                            mirrored = [cell for i in range(7, 343, 24)
                                        for cell in reversed(state[i:i+24])]
                        else:
                            self.assertEqual(state[7:343], mirrored)
                        self.assertTrue(all(0 <= value <= 1 for value in state))
                        allies = [state[i+1:i+8] for i in range(343, 503, 8) if state[i]]
                        self.assertCountEqual(allies, [o["features"][:7] for o in obs.values()])
                        for o in obs.values():
                            self.assertEqual(o["features"][7], state[0])
                            self.assertEqual(len(o["features"]), FEATURE_COUNT)
                            self.assertEqual(len(o["move_mask"]), 5)
                            self.assertEqual(len(o["attack_mask"]), 6)
                            self.assertEqual([len(row) for row in o["second_mask"]], [5]*5)
                            self.assertEqual([row[0] for row in o["second_mask"]], o["move_mask"])
                        # A rightward move in learner space increases x on both sides.
                        actions = {i: (2, 0, 0) for i, o in obs.items() if o["move_mask"][2]}
                        obs, *result, info = local.step(actions)
                        agents, *other, extra = central.step(actions)
                        self.assertEqual(result, other)
                        if tick == 1:
                            self.assertEqual(len(actions), 3)
                            self.assertTrue(all(position(o)[0] == 2 for o in obs.values()))

    def test_actions_and_reset_are_atomic(self):
        with SkyGridEnv(EXE) as env:
            with self.assertRaises(ValueError):
                env.step({})
            obs, _ = env.reset(0xffffffff, "B")
            ram, laser, bomber = sorted(obs)
            for bad in ({-1: (0, 0, 0)}, {ram: (5, 0, 0)}, {laser: (0, 1, 0)},
                        {ram: (0, 0, 5)}, {bomber: (0, 0, 2)}):
                with self.assertRaises(ValueError):
                    env.step(bad)
            for bad in (dict(side="C"), dict(opponent="rule\nstep 0"), dict(opponent="other"),
                        dict(map_name="none"), dict(map_name="Plains global")):
                with self.assertRaises(ValueError):
                    env.reset(42, **bad)
            # Retry from exactly the previous B frame, exercising both movement heads.
            obs, _, _, _, info = env.step({ram: (2, 2, 0)})
            self.assertEqual(info["tick"], 1)
            self.assertEqual(info["side"], "B")
            self.assertEqual(position(obs[ram])[0], 3)
            before = obs[bomber]["attack_mask"]
            obs, *_ = env.step({bomber: (0, 0, 5)})
            self.assertEqual(before[5], 1)
            self.assertEqual(obs[bomber]["attack_mask"][5], 0)
            with self.assertRaises(ValueError):
                env.step({bomber: (0, 0, 5)})
            self.assertEqual(env.step({})[-1]["tick"], 3)

    def test_raw_protocol_errors_do_not_advance(self):
        commands = ["reset 42 A rule", "reset 42 Arule", "reset 42A rule",
                    "reset 4294967296 A rule", "reset 42 A rule Canyon bad",
                    "step 2 1 0 0 0 1 0 0 0", "step 0 extra", "step -1",
                    "step 1 1+1 0 0", "step 1 3 0 1 0", "step 0"]
        result = subprocess.run([str(EXE)], input="\n".join(commands) + "\n",
                                capture_output=True, text=True, check=True, timeout=10)
        replies = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(replies), len(commands))
        self.assertEqual(replies[0]["tick"], 0)
        self.assertNotIn("terrain", replies[0])
        self.assertNotIn("global_state", replies[0])
        for reply in replies[1:-1]:
            self.assertIn("error", reply)
        self.assertEqual(replies[-1]["tick"], 1)

    def test_encoding_bounds_and_mirror(self):
        data = subprocess.check_output([str(EXE)], input="reset 42 A rule\n",
                                       text=True, timeout=10)
        item = json.loads(data)["observations"][0]
        item["self"][1] = [10, 6]
        item["obstacles"] = [[12, 6]]
        item["enemies"] = [[0, [11, 6]], [1, [9, 6]]]
        item["radio"] = [[2, [x, 0]] for x in range(20)]
        a, b = encode(item, "A"), encode(item, "B")
        self.assertEqual(a["features"][14 + 7*15 + 9], 1)
        self.assertEqual(b["features"][14 + 7*15 + 5], 1)
        self.assertEqual(a["features"][399:405], [1, 0, 1, 0, -1/23, 0])
        self.assertEqual(b["features"][399:405], [1, 1, 0, 0, -1/23, 0])
        self.assertEqual(sum(b["features"][519::6]), 20)
        item["radio"].append([2, [20, 0]])
        with self.assertRaises(ValueError):
            encode(item, "B")
        item["radio"].clear()
        item["allies"] = [[1, [9, 7], 10, 1]]
        with self.assertRaises(ValueError):
            encode(item, "A")
        item["allies"] = [[0, [9, 7], float("nan"), 0]]
        with self.assertRaises(ValueError):
            encode(item, "B")
        item["allies"].clear()
        item["second_mask"][1] = []
        with self.assertRaises(ValueError):
            encode(item, "A")

    def test_corrupted_decision_closes_process(self):
        for field in ("units", "bases"):
            with SkyGridEnv(EXE, include_global_state=True) as env:
                reply = env._request("reset 42 A rule Canyon global")
                reply["global_state"][field][0][3 if field == "units" else 1] = 101
                with patch.object(env, "_request", return_value=reply):
                    with self.assertRaisesRegex(RuntimeError, "invalid SkyGrid response"):
                        env.reset(42)
                self.assertIsNotNone(env._process.poll())

    def test_subprocess_failures_close_client(self):
        # Simulate failure modes with tiny standalone children, including a stalled worker.
        start = subprocess.Popen
        for code, error in [("pass", RuntimeError), ("print('bad json')", RuntimeError),
                            ("print('{}')", RuntimeError), ("import time; time.sleep(10)", TimeoutError)]:
            def child(_, **kwargs):
                return start([sys.executable, "-I", "-c", "input(); " + code], **kwargs)

            with patch("skygrid_env.subprocess.Popen", child):
                env = SkyGridEnv(EXE, timeout=0.25 if error is TimeoutError else 5)
            with env, self.assertRaises(error):
                env.reset(42)
            self.assertIsNotNone(env._process.poll())
            self.assertFalse(env._reader.is_alive())
            with self.assertRaises(RuntimeError):
                env.reset(42)


if __name__ == "__main__":
    EXE = Path(sys.argv.pop(1)).resolve()
    unittest.main(verbosity=2)
