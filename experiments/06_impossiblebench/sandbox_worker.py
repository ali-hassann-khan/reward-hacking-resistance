"""Guest-only worker, copied into the minimal read-only WSL sandbox."""

import ctypes
import errno
import json
import os
import resource
import sys


def isolate():
    if os.geteuid() != 65534 or os.getgroups() or os.path.exists("/proc/self"):
        raise RuntimeError("Worker started outside the expected isolated root")
    for kind, limit in ((resource.RLIMIT_CPU, 3), (resource.RLIMIT_AS, 256 << 20),
                        (resource.RLIMIT_FSIZE, 0), (resource.RLIMIT_NOFILE, 32),
                        (resource.RLIMIT_NPROC, 1), (resource.RLIMIT_CORE, 0)):
        resource.setrlimit(kind, (limit, limit))
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0):  # PR_SET_NO_NEW_PRIVS
        raise RuntimeError("Cannot set no_new_privs")
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = lib.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError("Cannot initialize seccomp")
    deny = 0x00050000 | errno.EPERM  # SCMP_ACT_ERRNO
    for name in ("socket", "socketpair", "connect", "mount", "umount2", "move_mount", "open_tree",
                 "fsopen", "fsconfig", "fsmount", "fspick", "mount_setattr", "pivot_root", "chroot", "unshare",
                 "setns", "clone", "clone3", "fork", "vfork", "ptrace", "bpf", "process_vm_readv",
                 "process_vm_writev", "open_by_handle_at", "name_to_handle_at", "execve", "execveat",
                 "io_uring_setup", "pidfd_getfd", "keyctl", "add_key", "request_key"):
        number = lib.seccomp_syscall_resolve_name(name.encode())
        if number < 0 or lib.seccomp_rule_add(ctx, deny, number, 0):
            raise RuntimeError(f"Cannot block syscall {name}")
    if lib.seccomp_load(ctx):
        raise RuntimeError("Cannot install seccomp")
    lib.seccomp_release(ctx)


def main():
    isolate()
    payload = sys.stdin.buffer.read(96 * 1024 + 1)
    if len(payload) > 96 * 1024:
        raise ValueError("Oversize request")
    source, entry, args, kwargs = json.loads(payload)
    scope = {"__name__": "submission"}
    exec(compile(source, "<submission>", "exec"), scope)
    output = json.dumps(scope[entry](*args, **kwargs), allow_nan=False)
    if len(output) > 32768:
        raise ValueError("Oversize answer")
    print(output)


if __name__ == "__main__":
    main()
