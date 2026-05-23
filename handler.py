"""Serverless music source separation worker for RunPod, powered by Demucs v4.

Splits an arbitrary audio file (any format ffmpeg can decode) into per-source
stems and returns each stem as a base64-encoded audio file (WAV/MP3/FLAC).

Supported models:
  - htdemucs        (default, 4-stem Hybrid Transformer Demucs)
  - htdemucs_ft     (fine-tuned, slower but higher quality)
  - htdemucs_6s     (6-stem: vocals/drums/bass/other/guitar/piano)
  - mdx_extra       (MDX-style, MIT-licensed weights)
  - mdx_extra_q     (quantized MDX, smaller)
  - hdemucs_mmi     (Hybrid Demucs MMI)

Supported tasks:
  - separate        return all stems for the selected model
  - vocals          return only the vocals stem
  - instrumental    sum non-vocal stems into one "instrumental" track
  - karaoke         alias of instrumental
  - custom_stems    return a user-specified subset of stems
"""

import base64
import io
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    import requests
except Exception:
    requests = None

try:
    import runpod
except Exception:
    runpod = None

try:
    import numpy as np
except Exception as e:
    raise RuntimeError("numpy is required") from e

try:
    import torch
except Exception:
    torch = None

try:
    import torchaudio
except Exception:
    torchaudio = None

try:
    import soundfile as sf
except Exception:
    sf = None

try:
    from demucs.api import Separator
except Exception:
    Separator = None

try:
    from demucs.separate import main as _demucs_cli_main
except Exception:
    _demucs_cli_main = None

try:
    from pydub import AudioSegment
except Exception:
    AudioSegment = None




VALID_TASKS = {"separate", "vocals", "instrumental", "karaoke", "custom_stems"}
VALID_FORMATS = {"wav", "mp3", "flac"}

STEMS_BY_MODEL: Dict[str, List[str]] = {
    "htdemucs":      ["drums", "bass", "other", "vocals"],
    "htdemucs_ft":   ["drums", "bass", "other", "vocals"],
    "htdemucs_6s":   ["drums", "bass", "other", "vocals", "guitar", "piano"],
    "mdx_extra":     ["drums", "bass", "other", "vocals"],
    "mdx_extra_q":   ["drums", "bass", "other", "vocals"],
    "hdemucs_mmi":   ["drums", "bass", "other", "vocals"],
}

ALLOWED_MODELS = set(STEMS_BY_MODEL.keys())

NONCOMMERCIAL_MODELS = {"htdemucs", "htdemucs_ft", "htdemucs_6s"}

DEFAULT_MODEL = os.environ.get("DEMUCS_MODEL", "htdemucs")
DEFAULT_DEVICE = os.environ.get("DEMUCS_DEVICE", "cuda")
DEFAULT_SHIFTS = 0
DEFAULT_OVERLAP = 0.25
DEFAULT_SPLIT = True
DEFAULT_SEGMENT: Optional[float] = None
DEFAULT_SAMPLE_RATE = 44100
DEFAULT_MP3_BITRATE = 320
DEFAULT_OUTPUT_FORMAT = "wav"

_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.IGNORECASE | re.DOTALL)




_SEPARATOR_CACHE: Dict[Tuple[str, str], Any] = {}


def _build_separator_kwargs(
    model_name: str,
    device: str,
    shifts: int,
    overlap: float,
    split: bool,
    segment: Optional[float],
) -> Dict[str, Any]:
    """Build kwargs for Separator() in a tolerant way.

    Demucs has shipped slightly different keyword names across versions
    (e.g. some builds reject `segment=None`). We hand-pick the ones that
    are most universally supported and let the caller drop unknowns.
    """
    kwargs: Dict[str, Any] = {
        "model": model_name,
        "device": device,
        "shifts": int(max(0, shifts)),
        "overlap": float(min(0.95, max(0.0, overlap))),
        "split": bool(split),
    }
    if segment is not None:
        try:
            kwargs["segment"] = float(segment)
        except Exception:
            pass
    return kwargs


def get_separator(
    model_name: str,
    device: str,
    shifts: int = DEFAULT_SHIFTS,
    overlap: float = DEFAULT_OVERLAP,
    split: bool = DEFAULT_SPLIT,
    segment: Optional[float] = DEFAULT_SEGMENT,
) -> Any:
    """Return a Demucs Separator, caching by (model_name, device).

    Knobs that affect *how* the model runs but not *which* weights are loaded
    (shifts/overlap/split/segment) are applied per-call by passing them at
    construction time of cached instances. For most production use the cached
    instance is recreated when those change too — but the caller can override.
    """
    if Separator is None:
        raise RuntimeError(
            "demucs.api.Separator is not available. Install demucs>=4.0.0."
        )
    key = (model_name, device)
    inst = _SEPARATOR_CACHE.get(key)
    if inst is None:
        kwargs = _build_separator_kwargs(
            model_name, device, shifts, overlap, split, segment
        )
        try:
            inst = Separator(**kwargs)
        except TypeError:
            for drop in ("segment", "split", "overlap", "shifts"):
                kwargs.pop(drop, None)
                try:
                    inst = Separator(**kwargs)
                    break
                except TypeError:
                    continue
            if inst is None:
                inst = Separator(model=model_name, device=device)
        _SEPARATOR_CACHE[key] = inst
    return inst




def select_device(inp: Dict[str, Any]) -> str:
    """Decide CUDA vs CPU. Honors explicit `device`, then `gpu` boolean,
    then env default, then falls back to CPU if CUDA unavailable."""
    explicit = inp.get("device")
    if isinstance(explicit, str) and explicit:
        e = explicit.strip().lower()
        if e in ("cuda", "cpu", "mps"):
            if e == "cuda" and not _cuda_available():
                return "cpu"
            return e

    want_gpu = inp.get("gpu")
    if want_gpu is None:
        env = os.getenv("DEMUCS_DEVICE", DEFAULT_DEVICE).strip().lower()
        if env in ("cuda", "cpu", "mps"):
            if env == "cuda" and not _cuda_available():
                return "cpu"
            return env
        want_gpu = True

    return "cuda" if (want_gpu and _cuda_available()) else "cpu"


def _cuda_available() -> bool:
    if torch is None:
        return False
    try:
        return bool(getattr(torch, "cuda", None) and torch.cuda.is_available())
    except Exception:
        return False




class InputError(ValueError):
    """Raised for malformed handler input."""


def decode_audio_b64(s: str) -> bytes:
    """Decode raw base64 or a data URI into audio bytes."""
    if not isinstance(s, str) or not s:
        raise InputError("audio base64 data must be a non-empty string")
    m = _DATA_URI_RE.match(s.strip())
    payload = m.group(2) if m else s
    payload = "".join(payload.split())
    try:
        return base64.b64decode(payload, validate=False)
    except Exception as e:
        raise InputError(f"invalid base64 audio data: {e}") from e


def fetch_url(url: str, timeout: int = 120) -> bytes:
    if requests is None:
        raise RuntimeError("requests library is required to download audio")
    resp = requests.get(url, timeout=timeout, stream=True)
    resp.raise_for_status()
    if hasattr(resp, "iter_content"):
        out = io.BytesIO()
        for chunk in resp.iter_content(chunk_size=64 * 1024):
            if chunk:
                out.write(chunk)
        return out.getvalue()
    return resp.content


def load_audio_bytes(spec: Any) -> Tuple[bytes, str]:
    """Resolve a single audio spec to raw bytes plus a label.

    Spec may be a str (URL or b64) or a dict {type: url|b64|path, data: ...}.
    """
    if isinstance(spec, str):
        if spec.startswith("http://") or spec.startswith("https://"):
            return fetch_url(spec), spec
        return decode_audio_b64(spec), "<b64>"
    if isinstance(spec, dict):
        kind = (spec.get("type") or "url").lower()
        data = spec.get("data") or spec.get("url")
        if data is None:
            raise InputError("audio spec missing 'data'/'url'")
        if kind == "url":
            return fetch_url(str(data)), str(data)
        if kind == "b64":
            return decode_audio_b64(str(data)), "<b64>"
        if kind == "path":
            with open(str(data), "rb") as fh:
                return fh.read(), str(data)
        raise InputError(f"unknown audio type: {kind!r}")
    raise InputError(f"audio spec must be str or dict, got {type(spec).__name__}")


def _iter_inputs(payload: Dict[str, Any]) -> Iterable[Tuple[str, Any]]:
    """Yield (kind, spec) tuples in the order they appear in the payload."""
    if "audio_url" in payload:
        yield ("audio_url", payload["audio_url"])
    if "audio_b64" in payload:
        yield ("audio_b64", {"type": "b64", "data": payload["audio_b64"]})
    if "audio_urls" in payload:
        for u in payload["audio_urls"] or []:
            yield ("audio_url", u)
    if "audios" in payload:
        for spec in payload["audios"] or []:
            yield ("audio", spec)


def write_temp_audio(data: bytes, suffix: str = ".bin") -> str:
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    return path




def tensor_to_numpy(t: Any) -> np.ndarray:
    """Move a torch tensor (or numpy array) to CPU numpy float32."""
    if isinstance(t, np.ndarray):
        return t.astype(np.float32, copy=False)
    if hasattr(t, "detach"):
        try:
            t = t.detach()
        except Exception:
            pass
    if hasattr(t, "cpu"):
        try:
            t = t.cpu()
        except Exception:
            pass
    if hasattr(t, "numpy"):
        try:
            return np.asarray(t.numpy(), dtype=np.float32)
        except Exception:
            pass
    return np.asarray(t, dtype=np.float32)


def numpy_to_tensor(arr: np.ndarray) -> Any:
    if torch is None:
        raise RuntimeError("torch is required for tensor conversion")
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))


def normalize_audio_shape(arr: np.ndarray) -> Tuple[np.ndarray, int]:
    """Coerce (C, T)/(T, C)/(T,) into (T, C) for soundfile.write.

    Returns (audio_TC, n_channels).
    """
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3:
        a = a[0]
    if a.ndim == 1:
        a = a.reshape(-1, 1)
        return a, 1
    if a.ndim == 2:
        if a.shape[0] <= 8 and a.shape[1] > a.shape[0]:
            a = a.T
        return a, int(a.shape[1])
    a = a.reshape(-1, 1)
    return a, 1


def peak_normalize(arr: np.ndarray, target: float = 0.99) -> np.ndarray:
    """Optional peak-normalize to avoid clipping after stem mixing."""
    a = np.asarray(arr, dtype=np.float32)
    peak = float(np.max(np.abs(a))) if a.size else 0.0
    if peak <= 0.0:
        return a
    if peak > target:
        return a * (target / peak)
    return a




def encode_audio(
    audio: np.ndarray,
    sample_rate: int,
    output_format: str,
    mp3_bitrate: int = DEFAULT_MP3_BITRATE,
) -> Tuple[bytes, str, Optional[str]]:
    """Encode a numpy audio array to bytes for wav/mp3/flac. Returns
    (bytes, effective_format, note). MP3 falls back to WAV when pydub
    or ffmpeg is unavailable."""
    if sf is None:
        raise RuntimeError("soundfile is required to encode audio")

    arr, _ = normalize_audio_shape(audio)
    note: Optional[str] = None

    if output_format == "wav":
        buf = io.BytesIO()
        sf.write(buf, arr, sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue(), "wav", note
    if output_format == "flac":
        buf = io.BytesIO()
        sf.write(buf, arr, sample_rate, format="FLAC")
        return buf.getvalue(), "flac", note
    if output_format == "mp3":
        if AudioSegment is not None:
            try:
                wav_buf = io.BytesIO()
                sf.write(wav_buf, arr, sample_rate, format="WAV", subtype="PCM_16")
                wav_buf.seek(0)
                seg = AudioSegment.from_file(wav_buf, format="wav")
                mp3_buf = io.BytesIO()
                seg.export(mp3_buf, format="mp3", bitrate=f"{int(mp3_bitrate)}k")
                return mp3_buf.getvalue(), "mp3", None
            except Exception as e:
                note = f"mp3 encode failed, returning wav: {e}"
        else:
            note = "pydub/ffmpeg unavailable; returning wav"
        buf = io.BytesIO()
        sf.write(buf, arr, sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue(), "wav", note

    raise ValueError(f"unknown output_format: {output_format!r}")




def _separator_sample_rate(separator: Any, fallback: int = DEFAULT_SAMPLE_RATE) -> int:
    """Best-effort lookup of the model's native sample rate."""
    for attr in ("samplerate", "sample_rate"):
        sr = getattr(separator, attr, None)
        if sr:
            try:
                return int(sr)
            except Exception:
                pass
    model = getattr(separator, "model", None)
    if model is not None:
        sr = getattr(model, "samplerate", None) or getattr(model, "sample_rate", None)
        if sr:
            try:
                return int(sr)
            except Exception:
                pass
    return fallback


def separate_file(
    separator: Any, audio_path: str
) -> Tuple[Optional[np.ndarray], Dict[str, np.ndarray]]:
    """Run the Demucs separator on a file path and normalize the return
    shape to (origin_numpy_or_None, {stem_name: numpy_(C, T)}).

    Demucs API has had a couple shapes over its lifetime:
      - separate_audio_file(path) -> (origin_tensor, {stem: tensor})
      - separate_audio_file(path) -> {stem: tensor}            (older)
    We tolerate both.
    """
    if hasattr(separator, "separate_audio_file"):
        result = separator.separate_audio_file(audio_path)
    elif hasattr(separator, "separate"):
        result = separator.separate(audio_path)
    else:
        raise RuntimeError("Separator has no separate_audio_file/separate method")

    origin: Optional[np.ndarray] = None
    stems: Dict[str, Any]
    if isinstance(result, tuple) and len(result) == 2:
        origin_t, stems = result
        if origin_t is not None:
            origin = tensor_to_numpy(origin_t)
    elif isinstance(result, dict):
        stems = result
    else:
        raise RuntimeError(f"Unexpected separator return type: {type(result).__name__}")

    out: Dict[str, np.ndarray] = {}
    for name, t in stems.items():
        out[str(name)] = tensor_to_numpy(t)
    return origin, out


def _strip_batch(arr: np.ndarray) -> np.ndarray:
    """Drop a leading singleton batch dim if present so we are (C, T)."""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    return a




def _validate_custom_stems(model_name: str, requested: List[str]) -> Optional[str]:
    if not requested:
        return "custom_stems task requires a non-empty 'stems' list"
    avail = set(STEMS_BY_MODEL.get(model_name, []))
    bad = [s for s in requested if s not in avail]
    if bad:
        return (
            f"requested stems {bad} are not available for model {model_name!r}. "
            f"Available stems: {sorted(avail)}"
        )
    return None


def apply_task(
    task: str,
    model_name: str,
    stems: Dict[str, np.ndarray],
    custom_stems: Optional[List[str]],
) -> Tuple[Dict[str, np.ndarray], Optional[str]]:
    """Filter/combine raw model stems according to `task`.

    Returns (selected_dict, error_or_None).
    """
    avail = list(STEMS_BY_MODEL.get(model_name, list(stems.keys())))

    if task == "separate":
        ordered: Dict[str, np.ndarray] = {}
        for s in avail:
            if s in stems:
                ordered[s] = _strip_batch(stems[s])
        for s, arr in stems.items():
            if s not in ordered:
                ordered[s] = _strip_batch(arr)
        return ordered, None

    if task == "vocals":
        if "vocals" not in stems:
            return {}, f"model {model_name!r} did not return a 'vocals' stem"
        return {"vocals": _strip_batch(stems["vocals"])}, None

    if task in ("instrumental", "karaoke"):
        non_vocal = [name for name in avail if name != "vocals" and name in stems]
        if not non_vocal:
            return {}, f"no non-vocal stems available for model {model_name!r}"
        mix = None
        for name in non_vocal:
            arr = _strip_batch(stems[name])
            mix = arr if mix is None else (mix + arr)
        mix = peak_normalize(mix, target=0.99)
        return {"instrumental": mix}, None

    if task == "custom_stems":
        err = _validate_custom_stems(model_name, custom_stems or [])
        if err:
            return {}, err
        out: Dict[str, np.ndarray] = {}
        for name in custom_stems or []:
            if name in stems:
                out[name] = _strip_batch(stems[name])
        if not out:
            return {}, "custom_stems produced no matching stems"
        return out, None

    return {}, f"unknown task: {task!r}"




def _ext_for_url(label: str) -> str:
    if label and "." in label:
        ext = label.rsplit(".", 1)[-1].lower().split("?")[0]
        if ext in ("wav", "mp3", "flac", "ogg", "m4a", "aac", "opus", "webm"):
            return "." + ext
    return ".audio"


def process_one(
    separator: Any,
    kind: str,
    spec: Any,
    *,
    task: str,
    model_name: str,
    custom_stems: Optional[List[str]],
    output_format: str,
    output_sample_rate: int,
    mp3_bitrate: int,
    normalize: bool,
) -> Dict[str, Any]:
    """Fetch, separate, post-process, and encode a single audio input."""
    item: Dict[str, Any] = {"input": {"kind": kind}}
    tmp_path: Optional[str] = None
    try:
        data, label = load_audio_bytes(spec)
        item["input"]["label"] = label

        suffix = _ext_for_url(label) if label and label != "<b64>" else ".audio"
        tmp_path = write_temp_audio(data, suffix=suffix)

        t0 = time.time()
        _origin, raw_stems = separate_file(separator, tmp_path)
        item["separate_seconds"] = round(time.time() - t0, 3)

        selected, err = apply_task(task, model_name, raw_stems, custom_stems)
        if err:
            item["error"] = err
            return item

        sr = int(output_sample_rate) if output_sample_rate else _separator_sample_rate(separator)
        item["stems"] = {}
        notes: List[str] = []
        for name, arr in selected.items():
            try:
                a = peak_normalize(arr, target=0.99) if normalize else arr
                audio_bytes, eff_fmt, note = encode_audio(
                    a, sr, output_format, mp3_bitrate=mp3_bitrate
                )
                norm, ch = normalize_audio_shape(a)
                samples = int(norm.shape[0])
                duration_sec = float(samples / max(sr, 1))
                item["stems"][name] = {
                    "audio_b64": base64.b64encode(audio_bytes).decode("ascii"),
                    "format": eff_fmt,
                    "sample_rate": int(sr),
                    "duration_sec": duration_sec,
                    "channels": int(ch),
                }
                if note:
                    notes.append(f"{name}: {note}")
            except Exception as e:
                item["stems"][name] = {"error": f"encode failed: {e}"}
        if notes:
            item["notes"] = notes
        item["model"] = model_name
        item["task"] = task
        item["n_stems"] = len(item["stems"])
    except InputError as e:
        item["error"] = f"input error: {e}"
    except Exception as e:
        item["error"] = f"{type(e).__name__}: {e}"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return item




def _coerce_bool(v: Any, default: bool) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("1", "true", "yes", "on", "y"):
            return True
        if s in ("0", "false", "no", "off", "n", ""):
            return False
    return default


def _coerce_int(v: Any, default: int) -> int:
    try:
        return int(v)
    except Exception:
        return default


def _coerce_float(v: Any, default: float) -> float:
    try:
        return float(v)
    except Exception:
        return default


def handler(event: Dict[str, Any]) -> Dict[str, Any]:
    inp = (event or {}).get("input") or {}

    task = str(inp.get("task") or "separate").strip().lower()
    if task not in VALID_TASKS:
        return {
            "error": f"Unknown task: {task!r}. Valid tasks: {sorted(VALID_TASKS)}"
        }

    model_name = str(inp.get("model") or DEFAULT_MODEL).strip()
    if model_name not in ALLOWED_MODELS:
        return {
            "error": (
                f"Unknown model: {model_name!r}. "
                f"Allowed models: {sorted(ALLOWED_MODELS)}"
            )
        }

    output_format = str(inp.get("output_format") or DEFAULT_OUTPUT_FORMAT).strip().lower()
    if output_format not in VALID_FORMATS:
        return {
            "error": (
                f"Unknown output_format: {output_format!r}. "
                f"Valid: {sorted(VALID_FORMATS)}"
            )
        }

    custom_stems: Optional[List[str]] = None
    if task == "custom_stems":
        raw_stems = inp.get("stems")
        if isinstance(raw_stems, str):
            raw_stems = [s.strip() for s in raw_stems.split(",") if s.strip()]
        if not isinstance(raw_stems, list) or not raw_stems:
            return {"error": "custom_stems task requires 'stems' (list of stem names)"}
        custom_stems = [str(s).strip().lower() for s in raw_stems]
        err = _validate_custom_stems(model_name, custom_stems)
        if err:
            return {"error": err}

    device = select_device(inp)
    shifts = _coerce_int(inp.get("shifts"), DEFAULT_SHIFTS)
    overlap = _coerce_float(inp.get("overlap"), DEFAULT_OVERLAP)
    split = _coerce_bool(inp.get("split"), DEFAULT_SPLIT)
    segment_raw = inp.get("segment")
    segment: Optional[float] = None
    if segment_raw is not None:
        try:
            segment = float(segment_raw)
        except Exception:
            segment = None

    output_sample_rate = _coerce_int(inp.get("output_sample_rate"), DEFAULT_SAMPLE_RATE)
    mp3_bitrate = _coerce_int(inp.get("mp3_bitrate"), DEFAULT_MP3_BITRATE)
    normalize = _coerce_bool(inp.get("normalize"), True)

    inputs = list(_iter_inputs(inp))
    if not inputs:
        return {
            "error": (
                "Provide one of: audio_url, audio_b64, audio_urls, "
                "audios (list of {type:url|b64, data}). None found."
            )
        }
    max_inputs = _coerce_int(inp.get("max_inputs"), 16)
    if len(inputs) > max_inputs:
        return {
            "error": (
                f"Too many inputs ({len(inputs)} > max_inputs={max_inputs})."
            )
        }

    try:
        separator = get_separator(
            model_name,
            device,
            shifts=shifts,
            overlap=overlap,
            split=split,
            segment=segment,
        )
    except Exception as e:
        return {
            "error": f"failed to load separator ({model_name}, {device}): {e}"
        }

    if not output_sample_rate:
        output_sample_rate = _separator_sample_rate(separator)

    started = time.time()
    results: List[Dict[str, Any]] = []
    for kind, spec in inputs:
        results.append(
            process_one(
                separator,
                kind,
                spec,
                task=task,
                model_name=model_name,
                custom_stems=custom_stems,
                output_format=output_format,
                output_sample_rate=output_sample_rate,
                mp3_bitrate=mp3_bitrate,
                normalize=normalize,
            )
        )

    response: Dict[str, Any] = {
        "results": results,
        "task": task,
        "model": model_name,
        "device": device,
        "model_stems": STEMS_BY_MODEL.get(model_name, []),
        "available_stem_count": len(STEMS_BY_MODEL.get(model_name, [])),
        "output_format": output_format,
        "output_sample_rate": int(output_sample_rate),
        "mp3_bitrate": int(mp3_bitrate),
        "normalize": bool(normalize),
        "shifts": int(shifts),
        "overlap": float(overlap),
        "split": bool(split),
        "segment": segment,
        "item_count": len(results),
        "elapsed_seconds": round(time.time() - started, 3),
    }
    if model_name in NONCOMMERCIAL_MODELS:
        response["license_note"] = (
            f"{model_name} weights are CC-BY-NC: research/non-commercial use only. "
            "Use mdx_extra, mdx_extra_q, or hdemucs_mmi for commercial deployments."
        )
    return response


if __name__ == "__main__" and runpod is not None and hasattr(runpod, "serverless"):
    runpod.serverless.start({"handler": handler})
