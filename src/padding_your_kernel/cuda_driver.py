"""Small Windows x64 CUDA driver and NVRTC bindings for a single worker process."""

import ctypes as ct
import os
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import numpy as np


u32, i32, u64 = ct.c_uint32, ct.c_int32, ct.c_uint64
ptr, size_t = ct.c_void_p, ct.c_size_t


def _bind(lib, name, *types):
    fn = getattr(lib, name)
    fn.argtypes = types
    fn.restype = i32
    return fn


def _nvrtc():
    root = os.environ.get("CUDA_PATH")
    if root:
        for subdir in ("bin", "bin/x64"):
            binaries = sorted((Path(root) / subdir).glob("nvrtc64_*.dll"))
            if binaries:
                return binaries[-1].resolve()
    raise RuntimeError("找不到 NVRTC。请安装 CUDA Toolkit 并检查 CUDA_PATH。")


class Driver(ExitStack):
    """Releases events, modules, allocations, and the primary context on every exit."""

    def __enter__(self):
        if os.name != "nt" or ct.sizeof(ptr) != 8:
            raise RuntimeError("当前 CUDA 数据布局与动态链接接口要求 Windows x64。")
        try:
            self.cuda = ct.WinDLL("nvcuda.dll")
        except OSError as exc:
            raise RuntimeError("找不到 NVIDIA 驱动 nvcuda.dll。") from exc
        with ExitStack() as opened:
            dll = _nvrtc()
            opened.enter_context(os.add_dll_directory(str(dll.parent)))
            self.rtc = ct.CDLL(str(dll))
            self.call("cuInit", (u32,), 0)
            self.device = i32()
            self.call("cuDeviceGet", (ct.POINTER(i32), i32), ct.byref(self.device), 0)
            self.context = ptr()
            self.call("cuDevicePrimaryCtxRetain", (ct.POINTER(ptr), i32),
                      ct.byref(self.context), self.device)
            opened.callback(self.call, "cuDevicePrimaryCtxRelease_v2", (i32,), self.device)
            self.call("cuCtxSetCurrent", (ptr,), self.context)
            self.enter_context(opened.pop_all())
        return self

    def call(self, name, types, *args):
        status = _bind(self.cuda, name, *types)(*args)
        if status:
            identifier = ct.c_char_p()
            _bind(self.cuda, "cuGetErrorName", i32, ct.POINTER(ct.c_char_p))(
                status, ct.byref(identifier))
            msg = identifier.value.decode(errors="replace") if identifier.value else str(status)
            raise RuntimeError(f"{name}: {msg}")

    def attribute(self, number):
        value = i32()
        self.call("cuDeviceGetAttribute", (ct.POINTER(i32), i32, i32),
                  ct.byref(value), number, self.device)
        return value.value

    def metadata(self):
        name = ct.create_string_buffer(256)
        driver = i32()
        self.call("cuDeviceGetName", (ptr, i32, i32), name, len(name), self.device)
        self.call("cuDriverGetVersion", (ct.POINTER(i32),), ct.byref(driver))
        return {
            "device": name.value.decode(errors="replace"),
            "driver_api_version": driver.value,
            "compute_capability": f"{self.attribute(75)}.{self.attribute(76)}",
            "multiprocessors": self.attribute(16),
            "l2_capacity_bytes": self.attribute(38),
            "max_shared_bytes_per_sm": self.attribute(81),
        }

    def _rtc_buffer(self, program, name):
        size = size_t()
        status = _bind(self.rtc, f"nvrtcGet{name}Size", ptr, ct.POINTER(size_t))(
            program, ct.byref(size))
        if status:
            raise RuntimeError(f"nvrtcGet{name}Size: {status}")
        buffer = ct.create_string_buffer(size.value)
        status = _bind(self.rtc, f"nvrtcGet{name}", ptr, ptr)(program, buffer)
        if status:
            raise RuntimeError(f"nvrtcGet{name}: {status}")
        return buffer

    def compile(self, source, name):
        program = ptr()
        create = _bind(self.rtc, "nvrtcCreateProgram", ct.POINTER(ptr), ct.c_char_p,
                       ct.c_char_p, i32, ptr, ptr)
        status = create(ct.byref(program), source.encode(), b"kernel.cu", 0, None, None)
        if status:
            raise RuntimeError(f"nvrtcCreateProgram: {status}")
        try:
            arch = f"--gpu-architecture=sm_{self.attribute(75)}{self.attribute(76)}".encode()
            options = (ct.c_char_p * 2)(arch, b"--std=c++17")
            status = _bind(self.rtc, "nvrtcCompileProgram", ptr, i32, ptr)(
                program, len(options), options)
            if status:
                log = self._rtc_buffer(program, "ProgramLog").value.decode(errors="replace")
                raise RuntimeError(f"NVRTC {name} ({arch.decode()}): {log[:1500]}")
            image = self._rtc_buffer(program, "CUBIN")
        finally:
            _bind(self.rtc, "nvrtcDestroyProgram", ct.POINTER(ptr))(ct.byref(program))

        module, handle = ptr(), ptr()
        self.call("cuModuleLoadData", (ct.POINTER(ptr), ptr), ct.byref(module), image)
        self.callback(self.call, "cuModuleUnload", (ptr,), module)
        self.call("cuModuleGetFunction", (ct.POINTER(ptr), ptr, ct.c_char_p),
                  ct.byref(handle), module, name.encode())
        return Kernel(self, handle, sha256(image.raw).hexdigest())

    def alloc(self, size):
        location = u64()
        self.call("cuMemAlloc_v2", (ct.POINTER(u64), size_t), ct.byref(location), size)
        self.callback(self.call, "cuMemFree_v2", (u64,), location.value)
        return location.value

    def copy(self, destination, source, size):
        self.call("cuMemcpyDtoD_v2", (u64, u64, size_t), destination, source, size)

    def write(self, location, array):
        array = np.ascontiguousarray(array)
        self.call("cuMemcpyHtoD_v2", (u64, ptr, size_t), location, array.ctypes.data, array.nbytes)

    def read(self, location, shape, dtype):
        array = np.empty(shape, dtype=dtype)
        self.call("cuMemcpyDtoH_v2", (ptr, u64, size_t), array.ctypes.data, location, array.nbytes)
        return array

    def sync(self):
        self.call("cuCtxSynchronize", ())

    def event(self):
        e = ptr()
        self.call("cuEventCreate", (ptr, i32), ct.byref(e), 0)
        self.callback(self.call, "cuEventDestroy_v2", (ptr,), e)
        return e

    def texture(self, d, size):
        # CUDA_RESOURCE_DESC marks a linear allocation with float elements.
        resource = ct.create_string_buffer(144)
        i32.from_buffer(resource).value = 2
        u64.from_buffer(resource, 8).value = d
        i32.from_buffer(resource, 16).value = 32
        i32.from_buffer(resource, 20).value = 1
        size_t.from_buffer(resource, 24).value = size
        desc, obj = ct.create_string_buffer(128), u64()
        self.call("cuTexObjectCreate", (ptr, ptr, ptr, ptr),
                  ct.byref(obj), resource, desc, None)
        self.callback(self.call, "cuTexObjectDestroy", (u64,), obj.value)
        return obj.value


class Kernel:
    def __init__(self, driver, handle, digest):
        self.driver, self.handle, self.digest = driver, handle, digest

    def launch(self, args, grid, block):
        params = (ptr * len(args))(*(ct.addressof(arg) for arg in args))
        self.driver.call("cuLaunchKernel", (ptr,) + (u32,) * 7 + (ptr,) * 3,
                         self.handle, *grid, 1, *block, 1, 0, None, params, None)
