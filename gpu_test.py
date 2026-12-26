#!/usr/bin/env python3
"""Can this machine use its NVIDIA GPU? One file, any python3 (3.6+). No PyTorch, no internet, no root, no nvidia-smi.
    python3 gpu_test.py
Talks to the driver library directly: finds each GPU, then writes 1 GiB on it and reads some back.
"""
import ctypes, glob, os, sys

HINT = {100: "the driver sees no GPU: not attached to this VM / container, or hidden by CUDA_VISIBLE_DEVICES",
        101: "CUDA_VISIBLE_DEVICES names a GPU that isn't there",
        2: "the GPU's memory is full: another process is using it",
        46: "the GPU is busy or in exclusive mode: another process holds it",
        802: "the GPU isn't ready yet: on multi-GPU servers an admin must start nvidia-fabricmanager",
        803: "the driver was updated but not reloaded: an admin must reboot (this also breaks nvidia-smi)",
        804: "this driver doesn't support this GPU with the installed CUDA library",
        999: "unknown driver error: often fixed by a reboot or reloading nvidia_uvm (needs an admin)"}


def stop(msg):
    print("\nRESULT: NO, the GPU can't be used here.\n  " + msg)
    sys.exit(1)


print("Machine:               " + os.uname().nodename)
print("GPU device files:      " + (" ".join(sorted(glob.glob("/dev/nvidia[0-9]*"))) or "none"))
print("/dev/nvidia-uvm:       " + ("yes" if os.path.exists("/dev/nvidia-uvm") else "no"))
try:
    with open("/proc/driver/nvidia/version") as f:
        print("Loaded driver:         " + f.readline().strip())
except OSError:
    print("Loaded driver:         none found")
print("CUDA_VISIBLE_DEVICES:  " + os.environ.get("CUDA_VISIBLE_DEVICES", "not set"))

cuda = None
for name in ["libcuda.so.1", "libcuda.so"] + glob.glob("/usr/lib*/**/libcuda.so.1", recursive=True) + glob.glob("/usr/local/nvidia/lib*/libcuda.so.1"):
    try:
        cuda = ctypes.CDLL(name)
        break
    except OSError:
        pass
if cuda is None:
    stop("The NVIDIA driver library (libcuda.so.1) isn't installed, or this container was started without GPU access.")


def why(code):
    s = ctypes.c_char_p()
    try:
        cuda.cuGetErrorName(code, ctypes.byref(s))
    except AttributeError:
        pass
    return "error %d %s%s" % (code, (s.value or b"").decode(), ": " + HINT[code] if code in HINT else "")


code = cuda.cuInit(0)
if code:
    stop("The driver doesn't start: " + why(code))
v, n = ctypes.c_int(), ctypes.c_int()
cuda.cuDriverGetVersion(ctypes.byref(v))
print("Driver supports CUDA:  %d.%d" % (v.value // 1000, v.value % 1000 // 10))
code = cuda.cuDeviceGetCount(ctypes.byref(n))
if code or not n.value:
    stop(why(code or 100))

good = 0
for i in range(n.value):
    dev, name, total, free, tot = ctypes.c_int(), ctypes.create_string_buffer(100), ctypes.c_size_t(), ctypes.c_size_t(), ctypes.c_size_t()
    ctx, ptr, size, back = ctypes.c_void_p(), ctypes.c_uint64(), 1 << 30, (ctypes.c_ubyte * 4096)()
    cuda.cuDeviceGet(ctypes.byref(dev), i)
    cuda.cuDeviceGetName(name, 100, dev)
    cuda.cuDeviceTotalMem_v2(ctypes.byref(total), dev)
    label = "GPU %d: %s, %.0f GiB" % (i, name.value.decode(), total.value / 2.0**30)
    code = cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev)
    if not code:
        cuda.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(tot))
        label += ", %.0f free" % (free.value / 2.0**30)
        code = cuda.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(size))
        if not code:
            code = (cuda.cuMemsetD8_v2(ptr, ctypes.c_ubyte(171), ctypes.c_size_t(size))
                    or cuda.cuMemcpyDtoH_v2(back, ctypes.c_uint64(ptr.value + size - 4096), ctypes.c_size_t(4096)))
            cuda.cuMemFree_v2(ptr)
        cuda.cuCtxDestroy_v2(ctx)
    fine = not code and all(b == 171 for b in back)
    good += fine
    print("%s  ->  %s" % (label, "WORKS" if fine else "FAILED, " + (why(code) if code else "read back wrong data")))

if not good:
    stop("The driver finds a GPU, but using it fails. See the line above.")
print("\nRESULT: YES, %d of %d GPU(s) work." % (good, n.value))
if v.value < 12000:
    print("  But the driver is too old for the PyTorch in this repo: it needs CUDA 12.0 or newer (driver 525+).")
