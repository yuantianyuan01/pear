/* Preloaded into a galaxea_dojo rtx process (GalaxeaDojoProcesses.NVIDIA_ONE_GPU_SHIM): the open of a GPU's device
 * file (/dev/nvidia<minor>) other than GALAXEA_DOJO_NVIDIA_MINOR's fails with EPERM, as under a device cgroup that
 * grants the process one GPU, so the NVIDIA driver's Vulkan opens and keeps objects on that GPU alone, not on every GPU
 * of the machine. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

static int denied(const char *path) {
    if (path == NULL || strncmp(path, "/dev/nvidia", 11) != 0) return 0;
    const char *minor = path + 11;
    if (*minor < '0' || *minor > '9') return 0; /* nvidiactl, nvidia-uvm, nvidia-modeset, nvidia-caps */
    const char *allowed = getenv("GALAXEA_DOJO_NVIDIA_MINOR");
    return allowed != NULL && strcmp(minor, allowed) != 0;
}

static mode_t mode_of(int flags, va_list args) {
    return (flags & O_CREAT) || (flags & O_TMPFILE) == O_TMPFILE ? va_arg(args, mode_t) : 0;
}

#define DENY_OR(call)       \
    if (denied(path)) {     \
        errno = EPERM;      \
        return -1;          \
    }                       \
    return call

int open(const char *path, int flags, ...) {
    static int (*next)(const char *, int, ...);
    if (!next) next = dlsym(RTLD_NEXT, "open");
    va_list args; va_start(args, flags); mode_t mode = mode_of(flags, args); va_end(args);
    DENY_OR(next(path, flags, mode));
}

int open64(const char *path, int flags, ...) {
    static int (*next)(const char *, int, ...);
    if (!next) next = dlsym(RTLD_NEXT, "open64");
    va_list args; va_start(args, flags); mode_t mode = mode_of(flags, args); va_end(args);
    DENY_OR(next(path, flags, mode));
}

int openat(int dirfd, const char *path, int flags, ...) {
    static int (*next)(int, const char *, int, ...);
    if (!next) next = dlsym(RTLD_NEXT, "openat");
    va_list args; va_start(args, flags); mode_t mode = mode_of(flags, args); va_end(args);
    DENY_OR(next(dirfd, path, flags, mode));
}

int openat64(int dirfd, const char *path, int flags, ...) {
    static int (*next)(int, const char *, int, ...);
    if (!next) next = dlsym(RTLD_NEXT, "openat64");
    va_list args; va_start(args, flags); mode_t mode = mode_of(flags, args); va_end(args);
    DENY_OR(next(dirfd, path, flags, mode));
}

int __open_2(const char *path, int flags) {
    static int (*next)(const char *, int);
    if (!next) next = dlsym(RTLD_NEXT, "__open_2");
    DENY_OR(next(path, flags));
}

int __open64_2(const char *path, int flags) {
    static int (*next)(const char *, int);
    if (!next) next = dlsym(RTLD_NEXT, "__open64_2");
    DENY_OR(next(path, flags));
}

int __openat_2(int dirfd, const char *path, int flags) {
    static int (*next)(int, const char *, int);
    if (!next) next = dlsym(RTLD_NEXT, "__openat_2");
    DENY_OR(next(dirfd, path, flags));
}

int __openat64_2(int dirfd, const char *path, int flags) {
    static int (*next)(int, const char *, int);
    if (!next) next = dlsym(RTLD_NEXT, "__openat64_2");
    DENY_OR(next(dirfd, path, flags));
}
