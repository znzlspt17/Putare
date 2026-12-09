"""Windows ROCm group-64 packed ternary FP32 projection for gfx1201."""

import ctypes as ct
import os
from pathlib import Path
import threading
import weakref

import torch

_lock = threading.Lock()
_modules = {}
_validated_codes = {}
_dll_directories = []


def _check_codes(codes):
    # The normal in-place mutation APIs increment _version.  Retain only a weak
    # reference so completed model instances do not stay resident in VRAM.
    key = id(codes)
    try:
        version = codes._version
    except RuntimeError:
        version = None
    with _lock:
        prior = _validated_codes.get(key)
        if version is not None and prior is not None and prior[0]() is codes and prior[1] == version:
            return
    reserved = codes & (codes >> 1) & 0x55
    if bool(reserved.any().item()):
        raise ValueError('reserved ternary code 3 in packed weights')
    if version is not None:
        with _lock:
            _validated_codes[key] = (weakref.ref(codes, lambda ref, k=key: _validated_codes.pop(k, None)), version)


def validate(rotated, packed_codes, s0, log_mult, *, group=64, arithmetic='fp32'):
    if not all(isinstance(tensor, torch.Tensor) for tensor in (rotated, packed_codes, s0, log_mult)):
        raise ValueError('all arguments must be tensors')
    if arithmetic not in ('fp32', 'bf16_reference', 'wmma_bf16', 'wmma_fp32'):
        raise ValueError('unsupported arithmetic')
    expected_dtype = torch.bfloat16 if arithmetic == 'bf16_reference' else torch.float32
    if rotated.ndim != 2 or rotated.dtype != expected_dtype or not rotated.is_contiguous():
        raise ValueError(f'rotated input must be a contiguous {expected_dtype} matrix')
    tokens, width = rotated.shape
    if group not in (64, 128) or width <= 0 or width % group or tokens <= 0:
        raise ValueError('input shape must contain complete supported groups')
    if packed_codes.ndim not in (1, 2) or packed_codes.dtype != torch.uint8 or not packed_codes.is_contiguous():
        raise ValueError('packed codes must be a contiguous uint8 tensor')
    if s0.ndim != 2:
        raise ValueError('scale shape must be two-dimensional')
    rows = s0.shape[0]
    if rows <= 0 or packed_codes.numel() != rows * width // 4 or (packed_codes.ndim == 2 and packed_codes.shape != (rows, width // 4)):
        raise ValueError('packed codes shape does not match input')
    if any(value.dtype != torch.float32 or not value.is_contiguous() or value.shape != (rows, width // group)
           for value in (s0, log_mult)):
        raise ValueError('scale shape or dtype does not match packed codes')
    if any(value.device != rotated.device for value in (packed_codes, s0, log_mult)):
        raise ValueError('all tensors must use the same device')
    if max(tokens, rows, width) >= 2**31 or (tokens + 7) // 8 > 65535:
        raise ValueError('unsupported projection dimensions')
    _check_codes(packed_codes)
    return tokens, rows, width


def _bind(library, name, arguments):
    function = getattr(library, name)
    function.argtypes = arguments
    function.restype = ct.c_int
    return function


def _check(status, operation):
    if status:
        raise RuntimeError(f'{operation} failed with status {status}')


class _Module:
    def __init__(self, device):
        if os.name != 'nt':
            raise RuntimeError('packed HIP currently requires the Windows ROCm SDK')
        if torch.cuda.get_device_properties(device).gcnArchName.split(':')[0] != 'gfx1201':
            raise RuntimeError('packed HIP requires gfx1201')
        sdk = Path(torch.__file__).resolve().parent.parent / '_rocm_sdk_core' / 'bin'
        _dll_directories.append(os.add_dll_directory(str(sdk)))
        self.hip = ct.CDLL(str(sdk / 'amdhip64_7.dll'))
        self.rtc = ct.CDLL(str(sdk / 'hiprtc0716.dll'))
        pointer, integer, unsigned, size = ct.c_void_p, ct.c_int, ct.c_uint, ct.c_size_t
        create = _bind(self.rtc, 'hiprtcCreateProgram', [ct.POINTER(pointer), ct.c_char_p, ct.c_char_p, integer, pointer, pointer])
        compile_program = _bind(self.rtc, 'hiprtcCompileProgram', [pointer, integer, ct.POINTER(ct.c_char_p)])
        get_log_size = _bind(self.rtc, 'hiprtcGetProgramLogSize', [pointer, ct.POINTER(size)])
        get_log = _bind(self.rtc, 'hiprtcGetProgramLog', [pointer, pointer])
        get_code_size = _bind(self.rtc, 'hiprtcGetCodeSize', [pointer, ct.POINTER(size)])
        get_code = _bind(self.rtc, 'hiprtcGetCode', [pointer, pointer])
        destroy = _bind(self.rtc, 'hiprtcDestroyProgram', [ct.POINTER(pointer)])
        load = _bind(self.hip, 'hipModuleLoadData', [ct.POINTER(pointer), pointer])
        get_function = _bind(self.hip, 'hipModuleGetFunction', [ct.POINTER(pointer), pointer, ct.c_char_p])
        self.launch_kernel = _bind(self.hip, 'hipModuleLaunchKernel', [pointer, unsigned, unsigned, unsigned,
                                   unsigned, unsigned, unsigned, unsigned, pointer, ct.POINTER(pointer), pointer])
        source = Path(__file__).with_suffix('.hip').read_bytes()
        program = pointer()
        _check(create(ct.byref(program), source, b'packed_hip.hip', 0, None, None), 'hiprtcCreateProgram')
        try:
            options = (ct.c_char_p * 1)(b'--gpu-architecture=gfx1201')
            status = compile_program(program, len(options), options)
            if status:
                length = size()
                _check(get_log_size(program, ct.byref(length)), 'hiprtcGetProgramLogSize')
                message = ct.create_string_buffer(length.value or 1)
                _check(get_log(program, message), 'hiprtcGetProgramLog')
                raise RuntimeError(f'HIPRTC compile failed ({status}): {message.value.decode(errors="replace")}')
            length = size()
            _check(get_code_size(program, ct.byref(length)), 'hiprtcGetCodeSize')
            image = ct.create_string_buffer(length.value)
            _check(get_code(program, image), 'hiprtcGetCode')
        finally:
            _check(destroy(ct.byref(program)), 'hiprtcDestroyProgram')
        self.module = pointer()
        _check(load(ct.byref(self.module), image), 'hipModuleLoadData')
        self.functions = {}
        for name in ('ternary_group64_fp32', 'ternary_group64_wmma_bf16'):
            function = pointer()
            _check(get_function(ct.byref(function), self.module, name.encode()), 'hipModuleGetFunction')
            self.functions[name] = function

    def launch(self, name, grid, block, args, stream):
        params = (ct.c_void_p * len(args))(*(ct.cast(ct.pointer(arg), ct.c_void_p) for arg in args))
        _check(self.launch_kernel(self.functions[name], grid[0], grid[1], 1, block, 1, 1, 0,
                                  ct.c_void_p(stream), params, None), 'hipModuleLaunchKernel')


def _module(device):
    with _lock:
        if device not in _modules:
            _modules[device] = _Module(device)
        return _modules[device]


def prepare_scales(s0, log_mult, *, arithmetic='fp32'):
    if (not isinstance(s0, torch.Tensor) or not isinstance(log_mult, torch.Tensor)
            or s0.dtype != torch.float32 or log_mult.dtype != torch.float32
            or not s0.is_contiguous() or not log_mult.is_contiguous()
            or s0.shape != log_mult.shape or s0.device != log_mult.device):
        raise ValueError('scale preparation requires matching contiguous FP32 tensors')
    if arithmetic not in ('fp32', 'bf16_reference', 'wmma_bf16', 'wmma_fp32'):
        raise ValueError('unsupported arithmetic')
    scales = s0 * log_mult.exp()
    return scales.bfloat16().float() if arithmetic == 'bf16_reference' else scales


def linear(rotated, packed_codes, s0, log_mult, *, group=64, arithmetic='fp32', effective_scales=None):
    if not isinstance(rotated, torch.Tensor) or not rotated.is_cuda or not torch.version.hip:
        raise ValueError('packed HIP input must use a ROCm GPU')
    if torch.is_grad_enabled() and any(t.requires_grad for t in (rotated, s0, log_mult)):
        raise ValueError('packed HIP projection requires no_grad')
    tokens, rows, width = validate(rotated, packed_codes, s0, log_mult, group=group, arithmetic=arithmetic)
    with torch.cuda.device(rotated.device):
        if effective_scales is None:
            scales = prepare_scales(s0, log_mult, arithmetic=arithmetic)
        else:
            if (not isinstance(effective_scales, torch.Tensor) or effective_scales.dtype != torch.float32
                    or effective_scales.device != rotated.device or not effective_scales.is_contiguous()
                    or effective_scales.shape != s0.shape):
                raise ValueError('effective scales must match the original scale shape, device, and FP32 dtype')
            scales = effective_scales
        if arithmetic == 'bf16_reference':
            rotated_input = rotated.float()
        elif arithmetic in ('wmma_bf16', 'wmma_fp32'):
            rotated_input = rotated.bfloat16()
        else:
            rotated_input = rotated
        output = torch.empty((tokens, rows), device=rotated.device, dtype=torch.float32)
        stream = torch.cuda.current_stream(rotated.device)
        args = [ct.c_void_p(rotated_input.data_ptr())]
        residual = None
        if arithmetic in ('wmma_bf16', 'wmma_fp32'):
            if arithmetic == 'wmma_fp32':
                residual = (rotated - rotated_input.float()).bfloat16()
            args.append(ct.c_void_p(residual.data_ptr() if residual is not None else 0))
        args.extend(ct.c_void_p(tensor.data_ptr()) for tensor in (packed_codes, scales, output))
        args.extend((ct.c_int(tokens), ct.c_int(rows), ct.c_int(width), ct.c_int(group)))
        if arithmetic in ('wmma_bf16', 'wmma_fp32'):
            _module(rotated.device.index).launch('ternary_group64_wmma_bf16', ((rows + 15) // 16, (tokens + 15) // 16),
                                                 32, args, stream.cuda_stream)
        else:
            _module(rotated.device.index).launch('ternary_group64_fp32', (rows, (tokens + 7) // 8), 64, args, stream.cuda_stream)
        for tensor in (rotated, rotated_input, packed_codes, s0, log_mult, scales, output):
            tensor.record_stream(stream)
        if residual is not None:
            residual.record_stream(stream)
        return output.bfloat16() if arithmetic == 'bf16_reference' else output
