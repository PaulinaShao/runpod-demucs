"""CPU-runnable tests for the Demucs handler.

We stub out the heavy GPU/audio stack (demucs, torch, torchaudio, soundfile,
librosa, pydub) through sys.modules so the handler can be imported on a
vanilla machine with only `numpy` installed for real.
"""

import base64
import io
import os
import sys
import types
from typing import Any, Dict, List, Optional, Tuple

import numpy as np




class _FakeTensor:
    """Minimal duck-typed stand-in for a torch.Tensor backed by numpy."""

    def __init__(self, arr: np.ndarray):
        self._arr = np.asarray(arr, dtype=np.float32)

    @property
    def shape(self):
        return self._arr.shape

    def dim(self):
        return self._arr.ndim

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._arr

    def unsqueeze(self, axis: int):
        return _FakeTensor(np.expand_dims(self._arr, axis))

    def squeeze(self, axis: Optional[int] = None):
        if axis is None:
            return _FakeTensor(np.squeeze(self._arr))
        return _FakeTensor(np.squeeze(self._arr, axis=axis))


class _FakeCuda:
    @staticmethod
    def is_available():
        return False


class _FakeTorch(types.ModuleType):
    Tensor = _FakeTensor
    cuda = _FakeCuda()

    @staticmethod
    def from_numpy(arr):
        return _FakeTensor(np.asarray(arr))


_fake_torch = _FakeTorch("torch")
sys.modules["torch"] = _fake_torch




class _FakeTorchaudio(types.ModuleType):
    @staticmethod
    def load(path, *args, **kwargs):
        return _FakeTensor(np.zeros((2, 44100), dtype=np.float32)), 44100

    @staticmethod
    def save(path, tensor, sample_rate, *args, **kwargs):
        with open(path, "wb") as fh:
            fh.write(b"FAKE-TORCHAUDIO")


sys.modules["torchaudio"] = _FakeTorchaudio("torchaudio")




_STEMS_BY_MODEL = {
    "htdemucs":      ["drums", "bass", "other", "vocals"],
    "htdemucs_ft":   ["drums", "bass", "other", "vocals"],
    "htdemucs_6s":   ["drums", "bass", "other", "vocals", "guitar", "piano"],
    "mdx_extra":     ["drums", "bass", "other", "vocals"],
    "mdx_extra_q":   ["drums", "bass", "other", "vocals"],
    "hdemucs_mmi":   ["drums", "bass", "other", "vocals"],
}


_LAST_SEPARATOR: Optional["_FakeSeparator"] = None


class _FakeSeparator:
    """Records init kwargs and returns deterministic zero stems for the
    model's expected stem list."""

    def __init__(self, model="htdemucs", device="cpu", **kwargs):
        global _LAST_SEPARATOR
        self.model_name = model
        self.device = device
        self.init_kwargs = dict(kwargs)
        self.samplerate = 44100
        self.call_count = 0
        self.last_path: Optional[str] = None
        self.audio_channels = 2
        _LAST_SEPARATOR = self

    def _zero_stems(self) -> Dict[str, _FakeTensor]:
        stem_names = _STEMS_BY_MODEL.get(self.model_name, ["drums", "bass", "other", "vocals"])
        return {
            name: _FakeTensor(np.zeros((2, 44100 * 2), dtype=np.float32))
            for name in stem_names
        }

    def separate_audio_file(self, path) -> Tuple[_FakeTensor, Dict[str, _FakeTensor]]:
        self.call_count += 1
        self.last_path = path
        origin = _FakeTensor(np.zeros((2, 44100 * 2), dtype=np.float32))
        return origin, self._zero_stems()


demucs_pkg = types.ModuleType("demucs")
demucs_api = types.ModuleType("demucs.api")
demucs_api.Separator = _FakeSeparator
demucs_pkg.api = demucs_api

demucs_separate = types.ModuleType("demucs.separate")
demucs_separate.main = lambda *a, **kw: None
demucs_pkg.separate = demucs_separate

sys.modules["demucs"] = demucs_pkg
sys.modules["demucs.api"] = demucs_api
sys.modules["demucs.separate"] = demucs_separate




class _FakeSoundfile:
    write_calls: List[dict] = []

    @staticmethod
    def write(buf, data, samplerate, format="WAV", subtype=None):
        arr = np.asarray(data, dtype=np.float32)
        _FakeSoundfile.write_calls.append({
            "format": format,
            "subtype": subtype,
            "samplerate": samplerate,
            "shape": arr.shape,
        })
        header = (
            f"FAKE|{format}|{subtype}|sr={samplerate}|shape={arr.shape}".encode("ascii")
        )
        buf.write(header + b"\x00" + arr.tobytes())

    @staticmethod
    def read(buf, dtype="float32", always_2d=False):
        return np.zeros(1024, dtype=np.float32), 44100


sys.modules["soundfile"] = _FakeSoundfile




class _FakeLibrosa:
    @staticmethod
    def load(path_or_buf, sr=None, mono=True):
        n = max(1, int((sr or 44100) * 2))
        return np.zeros(n, dtype=np.float32), int(sr or 44100)


sys.modules["librosa"] = _FakeLibrosa




class _FakeResponse:
    def __init__(self, content: bytes, status_code: int = 200):
        self.content = content
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"http {self.status_code}")

    def iter_content(self, chunk_size: int = 65536):
        if self.content:
            yield self.content


class _FakeRequests:
    last_url: Optional[str] = None
    call_count: int = 0

    @classmethod
    def get(cls, url, timeout=60, stream=False):
        cls.last_url = url
        cls.call_count += 1
        return _FakeResponse(b"RIFF" + b"\x00" * 4096)


sys.modules["requests"] = _FakeRequests




runpod_mod = types.ModuleType("runpod")
runpod_mod.serverless = types.SimpleNamespace(start=lambda cfg: None)
sys.modules["runpod"] = runpod_mod




HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import handler as H




def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _b64_nonempty(s):
    _assert(isinstance(s, str) and len(s) > 0, "audio_b64 should be a non-empty string")
    raw = base64.b64decode(s)
    _assert(len(raw) > 0, "audio_b64 should decode to non-empty bytes")


def _reset_cache():
    """Clear the separator cache so each test gets a fresh _FakeSeparator."""
    H._SEPARATOR_CACHE.clear()




def test_stems_by_model_constant():
    _assert("htdemucs" in H.STEMS_BY_MODEL, "htdemucs missing")
    _assert("htdemucs_ft" in H.STEMS_BY_MODEL, "htdemucs_ft missing")
    _assert("htdemucs_6s" in H.STEMS_BY_MODEL, "htdemucs_6s missing")
    _assert("mdx_extra" in H.STEMS_BY_MODEL, "mdx_extra missing")
    _assert(len(H.STEMS_BY_MODEL["htdemucs"]) == 4, "htdemucs is 4-stem")
    _assert(len(H.STEMS_BY_MODEL["htdemucs_6s"]) == 6, "htdemucs_6s is 6-stem")
    _assert("vocals" in H.STEMS_BY_MODEL["htdemucs"], "vocals must be in 4-stem set")
    _assert("guitar" in H.STEMS_BY_MODEL["htdemucs_6s"], "guitar must be in 6-stem set")
    _assert("piano" in H.STEMS_BY_MODEL["htdemucs_6s"], "piano must be in 6-stem set")


def test_decode_audio_b64_raw():
    payload = base64.b64encode(b"hello-audio").decode("ascii")
    _assert(H.decode_audio_b64(payload) == b"hello-audio", "raw b64")


def test_decode_audio_b64_data_uri():
    payload = base64.b64encode(b"audio-data").decode("ascii")
    out = H.decode_audio_b64(f"data:audio/wav;base64,{payload}")
    _assert(out == b"audio-data", f"data uri: {out!r}")


def test_decode_audio_b64_rejects_empty():
    try:
        H.decode_audio_b64("")
        raise AssertionError("expected InputError for empty input")
    except H.InputError:
        pass


def test_select_device_cpu_when_no_cuda():
    d = H.select_device({"gpu": True})
    _assert(d == "cpu", f"expected cpu fallback, got {d}")
    d = H.select_device({"device": "cuda"})
    _assert(d == "cpu", f"explicit cuda should fall back to cpu, got {d}")
    d = H.select_device({"device": "cpu"})
    _assert(d == "cpu", "explicit cpu honored")


def test_load_audio_bytes_string_b64():
    payload = base64.b64encode(b"raw-bytes").decode("ascii")
    data, label = H.load_audio_bytes(payload)
    _assert(data == b"raw-bytes", f"got {data!r}")
    _assert(label == "<b64>", f"label: {label}")


def test_load_audio_bytes_string_url():
    data, label = H.load_audio_bytes("https://example.com/x.wav")
    _assert(isinstance(data, (bytes, bytearray)) and len(data) > 0, "url fetched")
    _assert(label == "https://example.com/x.wav", "label is the URL")


def test_load_audio_bytes_dict_url():
    data, label = H.load_audio_bytes({"type": "url", "data": "https://example.com/y.wav"})
    _assert(len(data) > 0 and label == "https://example.com/y.wav", "dict url")


def test_load_audio_bytes_dict_b64():
    payload = base64.b64encode(b"hi").decode("ascii")
    data, label = H.load_audio_bytes({"type": "b64", "data": payload})
    _assert(data == b"hi" and label == "<b64>", f"dict b64: {data!r}, {label!r}")


def test_iter_inputs_dispatch():
    payload = base64.b64encode(b"x").decode("ascii")
    inp = {
        "audio_url": "https://a/1.wav",
        "audio_b64": payload,
        "audio_urls": ["https://a/2.wav", "https://a/3.wav"],
        "audios": [{"type": "url", "data": "https://a/4.wav"}],
    }
    items = list(H._iter_inputs(inp))
    kinds = [k for k, _ in items]
    _assert(kinds == ["audio_url", "audio_b64", "audio_url", "audio_url", "audio"],
            f"dispatch order: {kinds}")
    _assert(len(items) == 5, f"5 items: {len(items)}")


def test_normalize_audio_shape_channels_first():
    a = np.zeros((2, 44100), dtype=np.float32)
    out, ch = H.normalize_audio_shape(a)
    _assert(out.shape == (44100, 2), f"shape: {out.shape}")
    _assert(ch == 2, f"ch: {ch}")


def test_normalize_audio_shape_mono_1d():
    a = np.zeros((44100,), dtype=np.float32)
    out, ch = H.normalize_audio_shape(a)
    _assert(out.shape == (44100, 1), f"shape: {out.shape}")
    _assert(ch == 1, f"ch: {ch}")


def test_peak_normalize_no_clip():
    a = np.array([0.5, -0.5], dtype=np.float32)
    out = H.peak_normalize(a, target=0.99)
    _assert(np.max(np.abs(out)) <= 0.99 + 1e-6, "no clipping")


def test_peak_normalize_loud():
    a = np.array([2.0, -2.0], dtype=np.float32)
    out = H.peak_normalize(a, target=0.99)
    _assert(abs(np.max(np.abs(out)) - 0.99) < 1e-4, f"normalized peak: {np.max(np.abs(out))}")


def test_apply_task_separate_4stem():
    stems = {n: np.zeros((2, 1024), dtype=np.float32) for n in _STEMS_BY_MODEL["htdemucs"]}
    out, err = H.apply_task("separate", "htdemucs", stems, None)
    _assert(err is None, f"unexpected err: {err}")
    _assert(set(out.keys()) == set(_STEMS_BY_MODEL["htdemucs"]), f"keys: {out.keys()}")
    _assert(len(out) == 4, f"n_stems: {len(out)}")


def test_apply_task_separate_6stem():
    stems = {n: np.zeros((2, 1024), dtype=np.float32) for n in _STEMS_BY_MODEL["htdemucs_6s"]}
    out, err = H.apply_task("separate", "htdemucs_6s", stems, None)
    _assert(err is None, f"unexpected err: {err}")
    _assert(len(out) == 6, f"n_stems: {len(out)}")
    _assert("guitar" in out and "piano" in out, "6-stem must include guitar+piano")


def test_apply_task_vocals_only():
    stems = {n: np.zeros((2, 1024), dtype=np.float32) for n in _STEMS_BY_MODEL["htdemucs"]}
    out, err = H.apply_task("vocals", "htdemucs", stems, None)
    _assert(err is None, f"err: {err}")
    _assert(list(out.keys()) == ["vocals"], f"keys: {list(out.keys())}")


def test_apply_task_instrumental_sums_non_vocals():
    stems = {
        "drums": np.ones((2, 4), dtype=np.float32) * 0.1,
        "bass": np.ones((2, 4), dtype=np.float32) * 0.1,
        "other": np.ones((2, 4), dtype=np.float32) * 0.1,
        "vocals": np.ones((2, 4), dtype=np.float32) * 0.99,
    }
    out, err = H.apply_task("instrumental", "htdemucs", stems, None)
    _assert(err is None, f"err: {err}")
    _assert(list(out.keys()) == ["instrumental"], f"keys: {list(out.keys())}")
    arr = out["instrumental"]
    _assert(abs(float(np.max(arr)) - 0.3) < 1e-3,
            f"instrumental should sum to 0.3 (no boost when below target), got {float(np.max(arr))}")


def test_apply_task_instrumental_peak_protects_clipping():
    stems = {
        "drums": np.ones((2, 4), dtype=np.float32) * 0.6,
        "bass": np.ones((2, 4), dtype=np.float32) * 0.6,
        "other": np.ones((2, 4), dtype=np.float32) * 0.6,
        "vocals": np.zeros((2, 4), dtype=np.float32),
    }
    out, err = H.apply_task("instrumental", "htdemucs", stems, None)
    _assert(err is None, f"err: {err}")
    arr = out["instrumental"]
    _assert(abs(float(np.max(arr)) - 0.99) < 1e-3,
            f"loud mix must be normalized to ~0.99, got {float(np.max(arr))}")


def test_apply_task_karaoke_alias():
    stems = {n: np.ones((2, 4), dtype=np.float32) * 0.1 for n in _STEMS_BY_MODEL["htdemucs"]}
    out, err = H.apply_task("karaoke", "htdemucs", stems, None)
    _assert(err is None, f"err: {err}")
    _assert(list(out.keys()) == ["instrumental"], "karaoke is an alias of instrumental")


def test_apply_task_custom_stems_filter():
    stems = {n: np.zeros((2, 1024), dtype=np.float32) for n in _STEMS_BY_MODEL["htdemucs"]}
    out, err = H.apply_task("custom_stems", "htdemucs", stems, ["bass", "drums"])
    _assert(err is None, f"err: {err}")
    _assert(set(out.keys()) == {"bass", "drums"}, f"keys: {out.keys()}")


def test_apply_task_custom_stems_rejects_unavailable():
    stems = {n: np.zeros((2, 1024), dtype=np.float32) for n in _STEMS_BY_MODEL["htdemucs"]}
    out, err = H.apply_task("custom_stems", "htdemucs", stems, ["guitar", "piano"])
    _assert(err is not None, "guitar/piano not available on htdemucs — should error")
    _assert("guitar" in err or "piano" in err, f"err mentions bad stem: {err}")


def test_encode_audio_wav():
    arr = np.zeros((2, 1024), dtype=np.float32)
    b, fmt, note = H.encode_audio(arr, 44100, "wav")
    _assert(fmt == "wav", f"fmt: {fmt}")
    _assert(len(b) > 0, "wav bytes nonempty")
    _assert(note is None, f"no note for wav: {note}")


def test_encode_audio_mp3_fallback_to_wav():
    arr = np.zeros((2, 1024), dtype=np.float32)
    b, fmt, note = H.encode_audio(arr, 44100, "mp3")
    _assert(len(b) > 0, "bytes nonempty")
    if fmt != "mp3":
        _assert(fmt == "wav", f"fallback fmt: {fmt}")
        _assert(note is not None, f"expected fallback note: {note}")


def test_encode_audio_flac():
    arr = np.zeros((2, 1024), dtype=np.float32)
    b, fmt, note = H.encode_audio(arr, 44100, "flac")
    _assert(fmt == "flac", f"fmt: {fmt}")
    _assert(len(b) > 0, "flac bytes nonempty")


def test_handler_unknown_task_rejected():
    out = H.handler({"input": {"task": "bogus", "audio_url": "https://x/y.wav"}})
    _assert("error" in out, f"should reject: {out}")


def test_handler_unknown_model_rejected():
    out = H.handler({"input": {"model": "bogus", "audio_url": "https://x/y.wav"}})
    _assert("error" in out and "Unknown model" in out["error"], f"err: {out}")


def test_handler_unknown_format_rejected():
    out = H.handler({"input": {"output_format": "ogg", "audio_url": "https://x/y.wav"}})
    _assert("error" in out and "output_format" in out["error"], f"err: {out}")


def test_handler_missing_input_rejected():
    out = H.handler({"input": {}})
    _assert("error" in out and "audio_url" in out["error"].lower(),
            f"empty input rejected: {out}")


def test_handler_custom_stems_requires_stems_list():
    _reset_cache()
    out = H.handler({
        "input": {
            "task": "custom_stems",
            "audio_url": "https://x/y.wav",
        }
    })
    _assert("error" in out and "custom_stems" in out["error"],
            f"missing stems: {out}")


def test_handler_custom_stems_rejects_invalid_for_model():
    _reset_cache()
    out = H.handler({
        "input": {
            "task": "custom_stems",
            "model": "htdemucs",
            "stems": ["guitar"],
            "audio_url": "https://x/y.wav",
        }
    })
    _assert("error" in out and "not available" in out["error"],
            f"invalid stem rejected: {out}")


def test_handler_end_to_end_separate_4stem():
    _reset_cache()
    _FakeSoundfile.write_calls = []
    out = H.handler({
        "input": {
            "task": "separate",
            "model": "htdemucs",
            "audio_url": "https://github.com/openai/whisper/raw/main/tests/jfk.flac",
        }
    })
    _assert("error" not in out, f"unexpected error: {out}")
    _assert(out["task"] == "separate", out)
    _assert(out["model"] == "htdemucs", out)
    _assert(out["item_count"] == 1, out)
    _assert(out["device"] == "cpu", f"forced cpu fallback: {out['device']}")
    res = out["results"][0]
    _assert("error" not in res, f"item err: {res}")
    _assert(res["n_stems"] == 4, f"4 stems: {res['n_stems']}")
    for name in ("drums", "bass", "other", "vocals"):
        _assert(name in res["stems"], f"missing stem: {name}")
        _b64_nonempty(res["stems"][name]["audio_b64"])
        _assert(res["stems"][name]["format"] == "wav", res["stems"][name])
        _assert(res["stems"][name]["sample_rate"] == 44100, res["stems"][name])
        _assert(res["stems"][name]["duration_sec"] > 0.0, res["stems"][name])
    _assert("license_note" in out, f"missing license note: {out.keys()}")


def test_handler_end_to_end_separate_6stem():
    _reset_cache()
    out = H.handler({
        "input": {
            "task": "separate",
            "model": "htdemucs_6s",
            "audio_url": "https://x/song.wav",
        }
    })
    _assert("error" not in out, f"unexpected error: {out}")
    res = out["results"][0]
    _assert(res["n_stems"] == 6, f"6 stems: {res['n_stems']}")
    for name in ("drums", "bass", "other", "vocals", "guitar", "piano"):
        _assert(name in res["stems"], f"missing stem: {name}")


def test_handler_end_to_end_vocals_only():
    _reset_cache()
    out = H.handler({
        "input": {
            "task": "vocals",
            "model": "htdemucs",
            "audio_url": "https://x/song.wav",
        }
    })
    _assert("error" not in out, f"unexpected: {out}")
    res = out["results"][0]
    _assert(res["n_stems"] == 1, f"vocals only: {res['n_stems']}")
    _assert(list(res["stems"].keys()) == ["vocals"], f"keys: {list(res['stems'].keys())}")
    _b64_nonempty(res["stems"]["vocals"]["audio_b64"])


def test_handler_end_to_end_karaoke():
    _reset_cache()
    out = H.handler({
        "input": {
            "task": "karaoke",
            "model": "htdemucs",
            "audio_url": "https://x/song.wav",
        }
    })
    _assert("error" not in out, f"unexpected: {out}")
    res = out["results"][0]
    _assert(list(res["stems"].keys()) == ["instrumental"], f"keys: {list(res['stems'].keys())}")
    _b64_nonempty(res["stems"]["instrumental"]["audio_b64"])


def test_handler_end_to_end_custom_stems():
    _reset_cache()
    out = H.handler({
        "input": {
            "task": "custom_stems",
            "model": "htdemucs_6s",
            "stems": ["vocals", "guitar"],
            "audio_url": "https://x/song.wav",
        }
    })
    _assert("error" not in out, f"unexpected: {out}")
    res = out["results"][0]
    _assert(set(res["stems"].keys()) == {"vocals", "guitar"},
            f"filtered: {res['stems'].keys()}")


def test_handler_end_to_end_batch():
    _reset_cache()
    out = H.handler({
        "input": {
            "task": "vocals",
            "model": "htdemucs",
            "audios": [
                {"type": "url", "data": "https://x/1.wav"},
                {"type": "url", "data": "https://x/2.wav"},
            ],
        }
    })
    _assert("error" not in out, f"unexpected: {out}")
    _assert(out["item_count"] == 2, out)
    for r in out["results"]:
        _assert("error" not in r, f"per-item: {r}")
        _b64_nonempty(r["stems"]["vocals"]["audio_b64"])


def test_handler_end_to_end_mp3_output():
    _reset_cache()
    out = H.handler({
        "input": {
            "task": "vocals",
            "model": "htdemucs",
            "audio_url": "https://x/song.wav",
            "output_format": "mp3",
        }
    })
    _assert("error" not in out, f"unexpected: {out}")
    res = out["results"][0]
    s = res["stems"]["vocals"]
    _b64_nonempty(s["audio_b64"])
    if s["format"] != "mp3":
        _assert(s["format"] == "wav", f"fallback: {s['format']}")


def test_handler_end_to_end_flac_output():
    _reset_cache()
    out = H.handler({
        "input": {
            "task": "vocals",
            "model": "htdemucs",
            "audio_url": "https://x/song.wav",
            "output_format": "flac",
        }
    })
    _assert("error" not in out, f"unexpected: {out}")
    _assert(out["results"][0]["stems"]["vocals"]["format"] == "flac",
            out["results"][0]["stems"]["vocals"])


def test_handler_mdx_extra_has_no_license_note():
    _reset_cache()
    out = H.handler({
        "input": {
            "task": "separate",
            "model": "mdx_extra",
            "audio_url": "https://x/song.wav",
        }
    })
    _assert("error" not in out, f"unexpected: {out}")
    _assert("license_note" not in out, f"mdx_extra is MIT, no note expected: {out.keys()}")


def test_handler_separator_cache():
    _reset_cache()
    _ = H.handler({
        "input": {"task": "vocals", "model": "htdemucs", "audio_url": "https://x/1.wav"}
    })
    inst1 = list(H._SEPARATOR_CACHE.values())[0]
    _ = H.handler({
        "input": {"task": "vocals", "model": "htdemucs", "audio_url": "https://x/2.wav"}
    })
    inst2 = list(H._SEPARATOR_CACHE.values())[0]
    _assert(inst1 is inst2, "separator should be reused from cache")
    _assert(inst1.call_count >= 2, f"call_count grew: {inst1.call_count}")


def test_handler_env_default_model():
    saved = os.environ.get("DEMUCS_MODEL")
    os.environ["DEMUCS_MODEL"] = "mdx_extra"
    try:
        H_module = sys.modules["handler"]
        old_default = H_module.DEFAULT_MODEL
        H_module.DEFAULT_MODEL = "mdx_extra"
        try:
            _reset_cache()
            out = H.handler({
                "input": {
                    "task": "separate",
                    "audio_url": "https://x/song.wav",
                }
            })
            _assert("error" not in out, f"unexpected: {out}")
            _assert(out["model"] == "mdx_extra", f"env default: {out['model']}")
        finally:
            H_module.DEFAULT_MODEL = old_default
    finally:
        if saved is None:
            os.environ.pop("DEMUCS_MODEL", None)
        else:
            os.environ["DEMUCS_MODEL"] = saved


def test_handler_max_inputs():
    _reset_cache()
    out = H.handler({
        "input": {
            "task": "vocals",
            "model": "htdemucs",
            "audio_urls": [f"https://x/{i}.wav" for i in range(20)],
            "max_inputs": 5,
        }
    })
    _assert("error" in out and "Too many" in out["error"], f"limit: {out}")


def test_handler_response_keys():
    _reset_cache()
    out = H.handler({
        "input": {
            "task": "separate",
            "model": "htdemucs",
            "audio_url": "https://x/song.wav",
        }
    })
    for k in ("results", "task", "model", "device", "model_stems",
              "available_stem_count", "output_format", "output_sample_rate",
              "mp3_bitrate", "normalize", "shifts", "overlap", "split",
              "segment", "item_count", "elapsed_seconds"):
        _assert(k in out, f"missing key: {k}")


def test_handler_input_b64_path():
    _reset_cache()
    payload = base64.b64encode(b"\x00" * 256).decode("ascii")
    out = H.handler({
        "input": {
            "task": "vocals",
            "model": "htdemucs",
            "audio_b64": payload,
        }
    })
    _assert("error" not in out, f"unexpected: {out}")
    _b64_nonempty(out["results"][0]["stems"]["vocals"]["audio_b64"])




TESTS = [
    test_stems_by_model_constant,
    test_decode_audio_b64_raw,
    test_decode_audio_b64_data_uri,
    test_decode_audio_b64_rejects_empty,
    test_select_device_cpu_when_no_cuda,
    test_load_audio_bytes_string_b64,
    test_load_audio_bytes_string_url,
    test_load_audio_bytes_dict_url,
    test_load_audio_bytes_dict_b64,
    test_iter_inputs_dispatch,
    test_normalize_audio_shape_channels_first,
    test_normalize_audio_shape_mono_1d,
    test_peak_normalize_no_clip,
    test_peak_normalize_loud,
    test_apply_task_separate_4stem,
    test_apply_task_separate_6stem,
    test_apply_task_vocals_only,
    test_apply_task_instrumental_sums_non_vocals,
    test_apply_task_instrumental_peak_protects_clipping,
    test_apply_task_karaoke_alias,
    test_apply_task_custom_stems_filter,
    test_apply_task_custom_stems_rejects_unavailable,
    test_encode_audio_wav,
    test_encode_audio_mp3_fallback_to_wav,
    test_encode_audio_flac,
    test_handler_unknown_task_rejected,
    test_handler_unknown_model_rejected,
    test_handler_unknown_format_rejected,
    test_handler_missing_input_rejected,
    test_handler_custom_stems_requires_stems_list,
    test_handler_custom_stems_rejects_invalid_for_model,
    test_handler_end_to_end_separate_4stem,
    test_handler_end_to_end_separate_6stem,
    test_handler_end_to_end_vocals_only,
    test_handler_end_to_end_karaoke,
    test_handler_end_to_end_custom_stems,
    test_handler_end_to_end_batch,
    test_handler_end_to_end_mp3_output,
    test_handler_end_to_end_flac_output,
    test_handler_mdx_extra_has_no_license_note,
    test_handler_separator_cache,
    test_handler_env_default_model,
    test_handler_max_inputs,
    test_handler_response_keys,
    test_handler_input_b64_path,
]


def main():
    failures = []
    for t in TESTS:
        name = t.__name__
        try:
            t()
            print(f"  PASS  {name}")
        except Exception as e:
            failures.append((name, str(e)))
            print(f"  FAIL  {name}: {e}")
    print()
    if failures:
        print(f"{len(failures)} test(s) FAILED")
        for n, m in failures:
            print(f"  - {n}: {m}")
        sys.exit(1)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
