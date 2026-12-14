import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from tritonx import dump_inputs, get_dump_output_dir, replay_inputs


class DumpReplayInputsTest(unittest.TestCase):
    def setUp(self):
        dump_dir = tempfile.TemporaryDirectory()
        self.addCleanup(dump_dir.cleanup)
        env = patch.dict(os.environ, {"TRITON_DUMP_DIR": dump_dir.name})
        env.start()
        self.addCleanup(env.stop)
        self.inputs_dir = Path(dump_dir.name) / "inputs"

    def test_dump_reuses_existing_signature_across_wrappers(self):
        def operator(x, scale=2):
            return x[0].item() * scale

        first = torch.tensor([2, 3], dtype=torch.int32)
        same_signature = torch.tensor([5, 6], dtype=torch.int32)
        capture = dump_inputs(operator)
        self.assertEqual(capture(first), 4)
        self.assertEqual(capture(x=same_signature), 10)
        self.assertEqual(capture(same_signature, scale=2), 10)

        fresh_capture = dump_inputs(operator)
        self.assertEqual(fresh_capture(x=same_signature, scale=2), 10)

        (case_path,) = self.inputs_dir.glob("*.pt")
        case = torch.load(case_path, weights_only=False)
        self.assertEqual(case["func_name"], "operator")
        self.assertEqual(case["inputs"]["scale"], 2)
        torch.testing.assert_close(case["inputs"]["x"], first)

        fresh_capture(torch.tensor([2, 3, 4], dtype=torch.int32))
        self.assertEqual(len(list(self.inputs_dir.glob("*.pt"))), 2)
        fresh_capture(first.to(torch.int64))
        self.assertEqual(len(list(self.inputs_dir.glob("*.pt"))), 3)

    def test_dump_excludes_parameter_from_signature_and_saves_its_value(self):
        @dump_inputs(do_not_hash="offset")
        def operator(value, offset):
            return value + offset

        self.assertEqual(operator(10, 3), 13)
        self.assertEqual(operator(10, 8), 18)

        (case_path,) = self.inputs_dir.glob("*.pt")
        case = torch.load(case_path, weights_only=False)
        self.assertEqual(case["inputs"], {"value": 10, "offset": 3})

    def test_dump_rejects_unknown_hash_exclusion_at_decoration(self):
        def operator(value):
            return value

        with self.assertRaisesRegex(ValueError, "unknown parameters.*missing"):
            dump_inputs(operator, do_not_hash="missing")

    def test_replay_restores_nested_tensors_and_regenerates_floats(self):
        @dump_inputs
        def operator(payload):
            return payload

        values = torch.full((2, 3), -1.0, dtype=torch.float32)
        integers = torch.tensor([1, 3], dtype=torch.int32)
        constant = torch.full((2,), 5, dtype=torch.int16)
        mask = torch.tensor([True, True, False, True, False, True])
        operator({"tensors": [values, (integers, constant, mask)], "scale": 2})

        runner = replay_inputs(operator, device="cpu", benchmark=False)
        (first,) = runner.replay_all()
        (second,) = runner.replay_all()
        restored = first["result"]
        self.assertIsInstance(restored, dict)
        self.assertEqual(restored["scale"], 2)
        self.assertIsInstance(restored["tensors"], list)
        restored_values, restored_exact = restored["tensors"]
        self.assertIsInstance(restored_exact, tuple)
        restored_integers, restored_constant, restored_mask = restored_exact
        torch.testing.assert_close(restored_integers, integers)
        torch.testing.assert_close(restored_constant, constant)
        torch.testing.assert_close(restored_mask, mask)
        self.assertEqual(restored_values.shape, values.shape)
        self.assertEqual(restored_values.dtype, values.dtype)
        self.assertEqual(restored_values.device.type, "cpu")
        torch.testing.assert_close(
            restored_values, second["result"]["tensors"][0], rtol=0, atol=0
        )

    def test_replay_selects_cases_and_reports_their_inputs(self):
        calls = []

        @dump_inputs
        def operator(value):
            calls.append(value)
            return value * 10

        @dump_inputs
        def other_operator(value):
            return value

        operator(3)
        (first_path,) = self.inputs_dir.glob("operator-*.pt")
        operator(7)
        (second_path,) = set(self.inputs_dir.glob("operator-*.pt")) - {first_path}
        other_operator(99)

        runner = replay_inputs(operator, device="cpu", benchmark=False)
        calls.clear()
        case_hash = second_path.stem.rsplit("-", 1)[1]
        self.assertEqual(runner.replay(case_hash), 70)
        self.assertEqual(calls, [7])

        calls.clear()
        references = []
        cases = runner.replay_all(ref_fn=references.append)
        self.assertCountEqual(calls, [3, 7])
        self.assertCountEqual(
            [(Path(case["file"]), case["result"]) for case in cases],
            [(first_path, 30), (second_path, 70)],
        )
        self.assertCountEqual(
            [(Path(ref["input_file"]), ref["value"]) for ref in references],
            [(first_path, 3), (second_path, 7)],
        )

    def test_replay_reports_missing_directory_and_unmatched_cases(self):
        @replay_inputs(device="cpu", benchmark=False)
        def operator(value):
            return value

        with self.assertRaises(FileNotFoundError):
            operator.replay_all()

        self.inputs_dir.mkdir()
        with self.assertRaises(RuntimeError):
            operator.replay_all()

    def test_calling_stacked_decorators_does_not_dump(self):
        @replay_inputs(device="cpu", benchmark=False)
        @dump_inputs
        def operator(value, *, scale=2):
            return value * scale

        self.assertEqual(operator(9, scale=3), 27)
        self.assertFalse(self.inputs_dir.exists())

    def test_cache_results_saves_mutated_buffer_under_input_filename(self):
        @dump_inputs
        def operator(out, value):
            initial = out.tolist()
            out.fill_(value)
            return initial

        original = torch.tensor([0, 2], dtype=torch.int32)
        operator(original.clone(), 7)
        (case_path,) = self.inputs_dir.glob("*.pt")

        runner = replay_inputs(operator, device="cpu", benchmark=False)
        self.assertEqual(
            runner.cache_results("out"), [{"file": str(case_path), "result": [0, 2]}]
        )

        outputs_path = Path(get_dump_output_dir()) / case_path.name
        case = torch.load(outputs_path, weights_only=False)
        self.assertEqual(case["func_name"], "operator")
        self.assertEqual(list(case["outputs"]), ["out"])
        cached_out = case["outputs"]["out"]
        self.assertEqual(cached_out.device.type, "cpu")
        torch.testing.assert_close(cached_out, torch.full_like(original, 7))
        saved_inputs = torch.load(case_path, weights_only=False)["inputs"]
        torch.testing.assert_close(saved_inputs["out"], original)
