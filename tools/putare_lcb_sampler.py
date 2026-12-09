"""Use the pinned llama.cpp sampler on logits from the direct PyTorch models."""

import ctypes as ct
import os
from pathlib import Path
import sys

import numpy as np


class _Token(ct.Structure):
    _fields_ = [("id", ct.c_int32), ("logit", ct.c_float), ("p", ct.c_float)]


class _Candidates(ct.Structure):
    _fields_ = [
        ("data", ct.POINTER(_Token)), ("size", ct.c_size_t),
        ("selected", ct.c_int64), ("sorted", ct.c_bool),
    ]


class _ChainParams(ct.Structure):
    _fields_ = [("no_perf", ct.c_bool)]


_DTYPE = np.dtype([("id", np.int32), ("logit", np.float32), ("p", np.float32)], align=True)


class LegacySampler:
    """One independent top-k → top-p → temperature → seeded draw chain per answer."""

    def __init__(self, library_dir, seed=42):
        if type(seed) is not int or not 0 <= seed < 2**32 - 1:
            raise ValueError("expected a deterministic uint32 seed")
        directory = Path(library_dir).resolve(strict=True)
        name = "llama.dll" if os.name == "nt" else "libllama.dylib" if sys.platform == "darwin" else "libllama.so"
        if os.name == "nt":
            with os.add_dll_directory(str(directory)):
                self._lib = ct.CDLL(str(directory / name))
        else:
            self._lib = ct.CDLL(str(directory / name))
        self.seed = seed
        self._chain = None
        self._buffer = None
        P = ct.c_void_p
        for fn, result, args in (
            ("llama_sampler_chain_default_params", _ChainParams, []),
            ("llama_sampler_chain_init", P, [_ChainParams]),
            ("llama_sampler_chain_add", None, [P, P]),
            ("llama_sampler_init_top_k", P, [ct.c_int32]),
            ("llama_sampler_init_top_p", P, [ct.c_float, ct.c_size_t]),
            ("llama_sampler_init_temp", P, [ct.c_float]),
            ("llama_sampler_init_dist", P, [ct.c_uint32]),
            ("llama_sampler_apply", None, [P, ct.POINTER(_Candidates)]),
            ("llama_sampler_accept", None, [P, ct.c_int32]),
            ("llama_sampler_free", None, [P]),
        ):
            method = getattr(self._lib, fn)
            method.restype, method.argtypes = result, args

    def __enter__(self):
        if self._chain:
            raise RuntimeError("sampler is already active")
        lib = self._lib
        self._chain = lib.llama_sampler_chain_init(lib.llama_sampler_chain_default_params())
        if not self._chain:
            raise RuntimeError("llama.cpp could not create a sampler chain")
        try:
            for init, args in (
                (lib.llama_sampler_init_top_k, (64,)),
                (lib.llama_sampler_init_top_p, (.95, 1)),
                (lib.llama_sampler_init_temp, (1.,)),
                (lib.llama_sampler_init_dist, (self.seed,)),
            ):
                component = init(*args)
                if not component:
                    raise RuntimeError("llama.cpp could not initialize a sampler")
                lib.llama_sampler_chain_add(self._chain, component)
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        if self._chain:
            self._lib.llama_sampler_free(self._chain)
            self._chain = None

    def __exit__(self, *exc):
        self.close()

    def sample(self, logits):
        if not self._chain:
            raise RuntimeError("use LegacySampler as a context manager")
        if hasattr(logits, "detach"):
            logits = logits.detach().float().cpu().numpy()
        values = np.asarray(logits, dtype=np.float32)
        if values.ndim != 1 or not 0 < values.size <= 2**31 - 1 or not np.isfinite(values).all():
            raise ValueError("expected finite one-dimensional vocabulary logits")
        if self._buffer is None or self._buffer.size != values.size:
            self._buffer = np.empty(values.size, dtype=_DTYPE)
        self._buffer["id"] = np.arange(values.size, dtype=np.int32)
        self._buffer["logit"] = values
        self._buffer["p"] = 0
        data = self._buffer.ctypes.data_as(ct.POINTER(_Token))
        candidates = _Candidates(data, len(values), -1, False)
        self._lib.llama_sampler_apply(self._chain, ct.byref(candidates))
        if not 0 <= candidates.selected < candidates.size:
            raise RuntimeError("llama.cpp did not select a token")
        token = int(candidates.data[candidates.selected].id)
        self._lib.llama_sampler_accept(self._chain, token)
        return token
