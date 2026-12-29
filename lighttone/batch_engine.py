"""Variable-length FP32 batches for the pinned, public, four-step Nano release."""

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort
import torch
from portable import graph_source
from runtime import LightTone, CudaGraph


def variable_graph(path, voice):
    # Model digests are checked by the base runtime before opening these graphs.
    if path.stem == "flow":
        model = onnx.load_model_from_string(graph_source(path, voice))
        g = model.graph
        (mask,) = [n for n in g.node if n.op_type == "ConstantOfShape"]
        if mask.name != "/ConstantOfShape":
            raise ValueError("Unexpected flow graph")
        # The single-utterance graph builds an all-ones mask from z.
        # Pass the true frame mask to the same consumers for padded batches.
        g.input.append(helper.make_tensor_value_info("frame_mask", TensorProto.FLOAT, ["branches", "frames"]))
        mask.CopyFrom(helper.make_node("Identity", ["frame_mask"], [mask.output[0]]))
    elif path.stem == "context":
        model = onnx.load(path, load_external_data=False)
        g = model.graph
        for v in (*g.input, *g.output):
            v.type.tensor_type.shape.dim[0].dim_param = "batch"
        # Original duration expansion explicitly took text[0] and indices[0].
        # Gather along the token axis with one index array per utterance.
        nodes = {n.name: n for n in g.node}
        first = nodes["/Gather_10"]
        h = first.input[0]
        idx = nodes["/Gather_11"].input[0]
        last = nodes["/Unsqueeze_6"]
        if any(nodes[k].op_type != "Gather" for k in ["/Gather_10", "/Gather_11", "/Gather_12"]):
            raise ValueError("Unexpected alignment graph")
        at = list(g.node).index(first)
        # GatherND(batch_dims=1) needs an extra trailing index axis.
        g.initializer.append(numpy_helper.from_array(np.array([2], np.int64), "index_axis"))
        unsqueeze = helper.make_node("Unsqueeze", [idx, "index_axis"], ["frame_ids"])
        gather = helper.make_node("GatherND", [h, "frame_ids"], list(last.output), batch_dims=1)
        for k in ["/Gather_10", "/Gather_11", "/Gather_12", "/Unsqueeze_6"]:
            g.node.remove(nodes[k])
        g.node.insert(at, unsqueeze)
        g.node.insert(at + 1, gather)
    elif path.stem == "decode":
        model = onnx.load(path, load_external_data=False)
        g = model.graph
        for v in (g.input[0], g.output[0]):
            v.type.tensor_type.shape.dim[0].dim_param = "batch"
        # A zero in an ONNX reshape copies the respective input dimension.
        for name, expected in [("/Constant", [1, -1, 24]), ("/Constant_1", [1, -1])]:
            (const,) = [n for n in g.node if n.name == name and n.op_type == "Constant"]
            tensor = const.attribute[0].t
            if numpy_helper.to_array(tensor).tolist() != expected:
                raise ValueError("Unexpected decoder reshape")
            tensor.CopyFrom(numpy_helper.from_array(np.array([0, *expected[1:]], np.int64)))
    else:
        raise ValueError(path)
    onnx.checker.check_model(model)
    return model.SerializeToString()


class DynamicGraph(CudaGraph):
    def __init__(self, path, voice, device, threads, stream):
        opt = ort.SessionOptions()
        opt.intra_op_num_threads, opt.inter_op_num_threads = threads, 1
        opt.use_deterministic_compute = True
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
        args = dict(
            device_id=device.index,
            user_compute_stream=str(stream.cuda_stream),
            arena_extend_strategy="kSameAsRequested",
            cudnn_conv_algo_search="HEURISTIC",
            use_tf32="0",
        )
        self.session = ort.InferenceSession(
            variable_graph(path, voice),
            opt,
            providers=[("CUDAExecutionProvider", args), "CPUExecutionProvider"],
        )
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("CUDA provider unavailable")
        self.outputs = [x.name for x in self.session.get_outputs()]
        self.device = device


class BatchNano(LightTone):
    def _open(self, name, voice=None):
        return DynamicGraph(
            self.root / "onnx" / (name + ".onnx"), voice, self.device, self.threads, self.stream
        )

    def _contexts(self, items, v):
        ids = [self.fe(text, lang) if isinstance(text, str) else text for lang, text, _ in items]
        b = len(ids)
        width = max(map(len, ids))
        code = torch.tensor(
            [list(row) + [0] * (width - len(row)) for row in ids], dtype=torch.long, device=self.device
        )
        capacity = min(1600, max(64, 4 * width))
        feeds = dict(
            code=code,
            manner=self._arr(v.manner).expand(b, -1, -1).contiguous(),
            stats=self._arr(v.stats).expand(b, -1).contiguous(),
            speed=torch.ones((b, 1), device=self.device),
        )
        for _ in range(2):
            pos = torch.arange(capacity, device=self.device, dtype=torch.float32)
            feeds["position"] = pos.expand(b, -1).contiguous()
            end, h = self.graph["context"].call(feeds, [(b, 1), (b, capacity, 256)])
            lengths = [int(n) for n in end.flatten().tolist()]
            if min(lengths) < 1 or max(lengths) > 1600:
                raise ValueError("Invalid duration")
            if max(lengths) <= capacity:
                return h[:, : max(lengths)].contiguous(), lengths
            capacity = max(lengths)
        raise ValueError("Inconsistent duration")

    @torch.inference_mode()
    def render(self, items, voice):
        """Each item is (language, text, seed). A batch uses one fixed voice."""
        with self.lock, torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            v = self._voice(voice)
            flow = self._flow(v)
            h, lengths = self._contexts(items, v)
            b, n = len(items), max(lengths)
            mask = (
                torch.arange(n, device=self.device)[None] < torch.tensor(lengths, device=self.device)[:, None]
            ).float()
            noise = [
                torch.randn(
                    (length, 48),
                    device=self.device,
                    dtype=torch.float32,
                    generator=torch.Generator(device=self.device).manual_seed(seed),
                )
                for length, (_, _, seed) in zip(lengths, items)
            ]
            x = torch.nn.utils.rnn.pad_sequence(noise, batch_first=True)
            cond = dict(
                h=h,
                frame_mask=mask,
                identity=self._arr(v.identity).expand(b, -1).contiguous(),
                tokens=self._arr(v.tokens).expand(b, -1, -1).contiguous(),
            )
            for step in range(4):
                (vel,) = flow.call(dict(z=x, t=x.new_full((b,), step / 4), **cond), [x.shape])
                x = x + vel / 4
            (y,) = self.graph["decode"].call(dict(z=x), [(b, n * 1024)])
            waves = y.cpu().numpy()
            clips = [w[: length * 1024].copy() for w, length in zip(waves, lengths)]
            if any(not np.isfinite(w).all() or abs(w).max() < 1e-7 for w in clips):
                raise ValueError("Invalid waveform")
            return clips


def synthesize_batch(model, voice, segmenter, lang, items, batch_size):
    """Time all text processing, acoustic inference, decoding and CPU transfer."""
    if not 1 <= batch_size <= 32:
        raise ValueError("Expected 1..32")
    flat, spans = [], []
    if lang == "ko" and hasattr(model, "ko_pool"):
        from run_eval import _korean_ids

        parts = model.ko_pool.map(_korean_ids, [s for s, _ in items])
    else:
        parts = [segmenter(s, lang, model.fe) for s, _ in items]
    for pieces, (_, seed) in zip(parts, items, strict=True):
        start = len(flat)
        for j, (language, piece) in enumerate(pieces):
            flat.append((language, piece, seed + j))
        spans.append((start, len(flat)))
    clips = []
    for start in range(0, len(flat), batch_size):
        clips.extend(model.render(flat[start : start + batch_size], voice))
    return [clips[a] if b == a + 1 else np.concatenate(clips[a:b]) for a, b in spans]
