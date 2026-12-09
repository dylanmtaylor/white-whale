#!/bin/sh
# Runs INSIDE the gdb sidecar, which shares the engine container's PID namespace (--pid=container:<name>) but NOT its
# mount namespace. Usage: sidecar_dump.sh stacks|threads|maps|pid   (ENGINE_EXE overrides the engine path; default: /usr/local/bin/white-whale, then the pre-rename /usr/local/bin/ds4-flash-rs)
#
# Why the explicit sysroot: gdb's default sysroot is "target:", which for a process in another mount namespace makes
# gdb setns() into that namespace to read /proc/<pid>/exe and every shared library. setns(CLONE_NEWNS) needs
# CAP_SYS_ADMIN; the sidecar only has SYS_PTRACE, so every read failed with EIO ("target:/proc/84/exe": could not open
# as an executable file: Input/output error) and gdb unwound with no executable, no libc and no unwind tables: all `??`
# (r3-kernels GX3, 2026-12-06). /proc/<pid>/root is the engine's root filesystem as seen from the shared PID namespace
# and needs only ptrace access, so pointing sysroot and the executable there gives full Rust + libc + libcuda symbols.
mode=${1:-stacks}
p=
for exe in ${ENGINE_EXE:-/usr/local/bin/white-whale /usr/local/bin/ds4-flash-rs}; do
    for d in /proc/[0-9]*; do                   # exact executable first (cmdline may be rewritten), then the old cmdline rule
        [ "$(readlink "$d/exe" 2>/dev/null)" = "$exe" ] && { p=${d#/proc/}; break; }
    done
    if [ -z "$p" ]; then
        for d in /proc/[0-9]*; do tr '\0' ' ' < "$d/cmdline" 2>/dev/null | grep -q "^$exe" && { p=${d#/proc/}; break; }; done
    fi
    [ -n "$p" ] && break
done
[ -n "$p" ] || { echo "sidecar: no process running ${ENGINE_EXE:-white-whale or ds4-flash-rs} in this PID namespace"; ps -eo pid,comm,args 2>/dev/null || ls /proc; exit 2; }
r=/proc/$p/root
case $mode in
pid) echo "$p" ;;
maps) cat "/proc/$p/maps" ;;                     # load bases: lets the stacks be re-symbolised offline if gdb ever fails
threads)                                         # cheap per-thread kernel view: state, wait channel, CPU time
    echo "tid comm state wchan utime stime"
    for t in /proc/$p/task/*; do
        tid=${t##*/}; comm=$(cat "$t/comm" 2>/dev/null)
        set -- $(sed 's/^.*) //' "$t/stat" 2>/dev/null)   # field 3 (state) is $1; utime/stime are fields 14/15
        st=$1; shift 11; ut=$1; stt=$2
        echo "$tid $(echo "$comm" | tr " " _) $st $(cat "$t/wchan" 2>/dev/null || echo -) $ut $stt"
    done ;;
stacks)
    echo "== engine pid $p (sidecar PID namespace) exe=$exe sysroot=$r $(date -Is)"
    ls -la "$r$exe"
    gdb -nx -batch \
        -ex 'set pagination off' -ex 'set width 0' -ex 'set confirm off' \
        -ex "set sysroot $r" \
        -ex "set debug-file-directory $r/usr/lib/debug:/usr/lib/debug" \
        -ex "file $r$exe" \
        -ex "attach $p" \
        -ex 'info threads' \
        -ex 'thread apply all bt' \
        -ex 'info sharedlibrary' \
        -ex 'detach' 2>&1 ;;
*) echo "usage: sidecar_dump.sh stacks|threads|maps|pid" >&2; exit 64 ;;
esac
