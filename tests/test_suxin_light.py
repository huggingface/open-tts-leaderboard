"""suxin-light backend: graph selection, CLI flags, and TTFA/quality extra metadata.

Run from the repository root: python -m unittest tests.test_suxin_light
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "suxin-light"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_eval import (  # noqa: E402
    FIXEDT1024_INPUT_LEN,
    GRAPH_CHOICES,
    GRAPHS,
    MODEL_REVISION,
    apply_fixed_input_len,
    build_parser,
    extra_metadata,
    resolve_fixed_input_len,
    resolve_graph,
    snapshot_allow_patterns,
)

PINNED_REVISION = "4a54dea750e439845b24bdbe0d3b75f17652b576"


class ResolveGraphTest(unittest.TestCase):
    def test_auto_cuda_selects_fixedt1024(self):
        self.assertEqual(resolve_graph("cuda", "auto"), "fixedT1024")
        self.assertEqual(resolve_graph("cuda:0", "auto"), "fixedT1024")
        self.assertEqual(resolve_graph("cuda:1", "auto"), "fixedT1024")

    def test_auto_cpu_selects_int8(self):
        self.assertEqual(resolve_graph("cpu", "auto"), "int8")

    def test_explicit_graphs(self):
        for device in ("cpu", "cuda", "cuda:0"):
            self.assertEqual(resolve_graph(device, "fp32"), "fp32")
            self.assertEqual(resolve_graph(device, "int8"), "int8")
            self.assertEqual(resolve_graph(device, "fixedT1024"), "fixedT1024")

    def test_graphs_map_onnx_files(self):
        self.assertEqual(GRAPHS["fp32"], "zh_en-suxin-light.onnx")
        self.assertEqual(GRAPHS["int8"], "zh_en-suxin-light.int8-excldec.onnx")
        self.assertEqual(GRAPHS["fixedT1024"], "zh_en-suxin-light.fixedT1024.onnx")

    def test_unknown_graph_exits(self):
        with self.assertRaises(SystemExit) as ctx:
            resolve_graph("cuda", "fp16")
        self.assertIn("fixedT1024", str(ctx.exception))

    def test_cpu_override_auto_is_int8(self):
        """SUXIN_DEVICE=cpu override: graph=auto stays INT8, not fixedT1024."""
        key = resolve_graph("cpu", "auto")
        self.assertEqual(key, "int8")
        self.assertEqual(resolve_fixed_input_len(key, None), 0)

    def test_official_quality_cuda_auto_is_fixedt1024(self):
        """Official quality: device=cuda:0 graph=auto → fixedT1024 + fixed_input_len=256."""
        key = resolve_graph("cuda:0", "auto")
        self.assertEqual(key, "fixedT1024")
        self.assertEqual(resolve_fixed_input_len(key, None), 256)


class ResolveFixedInputLenTest(unittest.TestCase):
    def test_auto_256_only_for_fixedt1024(self):
        self.assertEqual(resolve_fixed_input_len("fixedT1024", None), FIXEDT1024_INPUT_LEN)
        self.assertEqual(resolve_fixed_input_len("fixedT1024", None), 256)
        self.assertEqual(resolve_fixed_input_len("fp32", None), 0)
        self.assertEqual(resolve_fixed_input_len("int8", None), 0)

    def test_explicit_overrides_auto(self):
        self.assertEqual(resolve_fixed_input_len("fixedT1024", 0), 0)
        self.assertEqual(resolve_fixed_input_len("int8", 256), 256)
        self.assertEqual(resolve_fixed_input_len("fp32", 128), 128)

    def test_apply_sets_config(self):
        tts = SimpleNamespace(config=SimpleNamespace(fixed_input_len=0))
        apply_fixed_input_len(tts, 256)
        self.assertEqual(tts.config.fixed_input_len, 256)
        apply_fixed_input_len(tts, 0)
        self.assertEqual(tts.config.fixed_input_len, 0)


class SnapshotPatternsTest(unittest.TestCase):
    def test_includes_selected_onnx_and_json(self):
        for key, onnx_name in GRAPHS.items():
            with self.subTest(graph=key):
                patterns = snapshot_allow_patterns(onnx_name)
                self.assertIn("suxin_tts/**", patterns)
                self.assertIn(onnx_name, patterns)
                self.assertIn(onnx_name + ".json", patterns)
                self.assertEqual(len(patterns), 3)

    def test_fixedt1024_does_not_pull_int8(self):
        patterns = snapshot_allow_patterns(GRAPHS["fixedT1024"])
        self.assertIn("zh_en-suxin-light.fixedT1024.onnx", patterns)
        self.assertIn("zh_en-suxin-light.fixedT1024.onnx.json", patterns)
        self.assertNotIn(GRAPHS["int8"], patterns)
        self.assertNotIn(GRAPHS["fp32"], patterns)


class CliParserTest(unittest.TestCase):
    def setUp(self):
        self.parser = build_parser()

    def test_graph_choices(self):
        self.assertEqual(set(GRAPH_CHOICES), {"auto", "fp32", "int8", "fixedT1024"})
        action = next(a for a in self.parser._actions if a.dest == "graph")
        self.assertEqual(set(action.choices), set(GRAPH_CHOICES))

    def test_defaults(self):
        args = self.parser.parse_args([])
        self.assertEqual(args.graph, "auto")
        self.assertIsNone(args.fixed_input_len)
        self.assertEqual(args.revision, MODEL_REVISION)
        self.assertEqual(args.revision, PINNED_REVISION)
        self.assertEqual(args.device, "cuda")
        self.assertEqual(args.threads, 1)
        self.assertEqual(args.cudnn_conv_algo_search, "EXHAUSTIVE")

    def test_graph_fixedt1024(self):
        args = self.parser.parse_args(["--graph", "fixedT1024"])
        self.assertEqual(args.graph, "fixedT1024")

    def test_graph_fp32_and_int8(self):
        self.assertEqual(self.parser.parse_args(["--graph", "fp32"]).graph, "fp32")
        self.assertEqual(self.parser.parse_args(["--graph", "int8"]).graph, "int8")

    def test_unknown_graph_rejected(self):
        from io import StringIO
        from unittest.mock import patch

        with patch("sys.stderr", new=StringIO()), self.assertRaises(SystemExit):
            self.parser.parse_args(["--graph", "fp16"])

    def test_fixed_input_len_explicit(self):
        args = self.parser.parse_args(["--fixed_input_len", "256"])
        self.assertEqual(args.fixed_input_len, 256)
        args0 = self.parser.parse_args(["--fixed_input_len", "0"])
        self.assertEqual(args0.fixed_input_len, 0)

    def test_revision_override(self):
        args = self.parser.parse_args(["--revision", "abc123"])
        self.assertEqual(args.revision, "abc123")

    def test_cudnn_conv_algo_search_choices_and_override(self):
        action = next(a for a in self.parser._actions if a.dest == "cudnn_conv_algo_search")
        self.assertEqual(set(action.choices), {"EXHAUSTIVE", "HEURISTIC", "DEFAULT"})
        self.assertEqual(action.default, "EXHAUSTIVE")
        for value in ("EXHAUSTIVE", "HEURISTIC", "DEFAULT"):
            args = self.parser.parse_args(["--cudnn_conv_algo_search", value])
            self.assertEqual(args.cudnn_conv_algo_search, value)

    def test_unknown_cudnn_conv_algo_search_rejected(self):
        from io import StringIO
        from unittest.mock import patch

        with patch("sys.stderr", new=StringIO()), self.assertRaises(SystemExit):
            self.parser.parse_args(["--cudnn_conv_algo_search", "FAST"])

    def test_cpu_override_cli_resolves_int8_unpadded(self):
        """SUXIN_DEVICE=cpu override: CLI auto stays INT8 with fixed_input_len=0."""
        args = self.parser.parse_args(["--device", "cpu", "--graph", "auto"])
        graph_key = resolve_graph(args.device, args.graph)
        self.assertEqual(graph_key, "int8")
        self.assertEqual(resolve_fixed_input_len(graph_key, args.fixed_input_len), 0)

    def test_cuda_auto_cli_resolves_fixedt1024_padded(self):
        args = self.parser.parse_args(["--device", "cuda:0", "--graph", "auto"])
        graph_key = resolve_graph(args.device, args.graph)
        self.assertEqual(graph_key, "fixedT1024")
        self.assertEqual(resolve_fixed_input_len(graph_key, args.fixed_input_len), 256)


class ExtraMetadataTest(unittest.TestCase):
    def _args(self, **kwargs):
        defaults = dict(
            device="cpu", threads=4, revision=PINNED_REVISION,
            graph="auto", fixed_input_len=None,
        )
        defaults.update(kwargs)
        return SimpleNamespace(**defaults)

    def test_cpu_int8_records_zero_fixed_input_len(self):
        args = self._args(device="cpu", threads=4)
        graph_key = resolve_graph(args.device, args.graph)
        onnx_name = GRAPHS[graph_key]
        fixed = resolve_fixed_input_len(graph_key, args.fixed_input_len)
        extra = extra_metadata(args, graph_key, onnx_name, ["CPUExecutionProvider"], fixed)
        self.assertEqual(extra["graph"], "int8")
        self.assertEqual(extra["onnx"], "zh_en-suxin-light.int8-excldec.onnx")
        self.assertEqual(extra["fixed_input_len"], 0)
        self.assertEqual(extra["revision"], PINNED_REVISION)
        self.assertEqual(extra["device"], "cpu")
        self.assertEqual(extra["threads"], 4)
        self.assertEqual(extra["batch_size"], 1)
        self.assertEqual(extra["providers"], ["CPUExecutionProvider"])
        self.assertIn("first piece immediate", extra["streaming_api"])

    def test_cuda_fixedt1024_records_256(self):
        args = self._args(device="cuda:0", threads=1)
        graph_key = resolve_graph(args.device, args.graph)
        onnx_name = GRAPHS[graph_key]
        fixed = resolve_fixed_input_len(graph_key, args.fixed_input_len)
        extra = extra_metadata(
            args, graph_key, onnx_name, ["CUDAExecutionProvider", "CPUExecutionProvider"], fixed)
        self.assertEqual(extra["graph"], "fixedT1024")
        self.assertEqual(extra["onnx"], "zh_en-suxin-light.fixedT1024.onnx")
        self.assertEqual(extra["fixed_input_len"], 256)
        self.assertEqual(extra["revision"], PINNED_REVISION)
        self.assertEqual(extra["device"], "cuda:0")

    def test_explicit_fp32_records_zero_pad(self):
        args = self._args(device="cuda", graph="fp32")
        graph_key = resolve_graph(args.device, "fp32")
        extra = extra_metadata(
            args, graph_key, GRAPHS[graph_key], ["CUDAExecutionProvider"],
            resolve_fixed_input_len(graph_key, None),
        )
        self.assertEqual(extra["graph"], "fp32")
        self.assertEqual(extra["onnx"], "zh_en-suxin-light.onnx")
        self.assertEqual(extra["fixed_input_len"], 0)

    def test_required_keys_present(self):
        extra = extra_metadata(
            self._args(), "int8", GRAPHS["int8"], ["CPUExecutionProvider"], 0)
        for key in (
            "device", "threads", "revision", "graph", "onnx", "providers",
            "streaming_api", "batch_size", "fixed_input_len",
        ):
            self.assertIn(key, extra)


if __name__ == "__main__":
    unittest.main()
