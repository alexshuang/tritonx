import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from tritonx import dump_inputs, replay, replay_inputs


class DumpInputsSamplingTest(unittest.TestCase):
    def setUp(self):
        dump_dir = tempfile.TemporaryDirectory()
        self.addCleanup(dump_dir.cleanup)
        env = patch.dict(os.environ, {"TRITON_DUMP_DIR": dump_dir.name})
        env.start()
        self.addCleanup(env.stop)
        self.inputs_dir = Path(dump_dir.name) / "inputs"

    def replay_results(self, operator):
        runner = replay_inputs(operator, device="cpu", benchmark=False)
        return sorted(case["result"] for case in runner.replay_all())

    def test_power_of_two_captures_and_replays(self):
        calls = []

        @dump_inputs(sampling="power_of_2")
        def operator(x):
            calls.append(x.shape[0])
            return x.shape[0]

        with patch.object(
            replay, "_compute_inputs_sha256", wraps=replay._compute_inputs_sha256
        ) as compute_hash:
            for step in range(1, 1025):
                self.assertEqual(operator(torch.empty(step, dtype=torch.float32)), step)

        sampled_steps = [1 << exponent for exponent in range(11)]
        self.assertEqual(calls, list(range(1, 1025)))
        self.assertEqual(compute_hash.call_count, len(sampled_steps))
        self.assertEqual(len(list(self.inputs_dir.glob("*.pt"))), len(sampled_steps))
        self.assertEqual(self.replay_results(operator), sampled_steps)

    def test_cache_hits_count_and_dump_false_does_not(self):
        @dump_inputs(sampling="power_of_2")
        def operator(value):
            return value

        self.assertEqual(operator(10, dump=False), 10)
        for value in (1, 1, 3, 4):
            operator(value)

        self.assertEqual(self.replay_results(operator), [1, 4])

    def test_inherited_wrapper_counts_from_one_in_another_process(self):
        @dump_inputs(sampling="power_of_2")
        def operator(value):
            return value

        operator(1)
        operator(2)
        child_pid = os.getpid() + 1
        with patch.object(replay.os, "getpid", return_value=child_pid):
            for value in (10, 20, 30):
                operator(value)
        operator(3)
        operator(4)

        self.assertEqual(self.replay_results(operator), [1, 2, 4, 10, 20])

    def test_wrappers_have_independent_counters_and_default_captures_all(self):
        sample = dump_inputs(sampling="power_of_2")

        @sample
        def first(value):
            return value

        @sample
        def second(value):
            return value

        @dump_inputs
        def all_calls(value):
            return value

        for value in (1, 2, 3):
            first(value)
            all_calls(value)
        for value in (10, 20, 30):
            second(value)

        self.assertEqual(self.replay_results(first), [1, 2])
        self.assertEqual(self.replay_results(second), [10, 20])
        self.assertEqual(self.replay_results(all_calls), [1, 2, 3])

    def test_overwrite_only_applies_to_sampled_calls(self):
        @dump_inputs(sampling="power_of_2", overwrite=True, do_not_hash="value")
        def operator(value):
            return value

        for value in (1, 2, 3):
            operator(value)

        (file_path,) = self.inputs_dir.glob("*.pt")
        self.assertEqual(torch.load(file_path, weights_only=False)["inputs"]["value"], 2)
        operator(4)
        self.assertEqual(torch.load(file_path, weights_only=False)["inputs"]["value"], 4)

    def test_invalid_sampling_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "sampling must be"):
            dump_inputs(sampling="unknown")
