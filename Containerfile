# Containerfile — Podman/OCI build for laughing-man (Linux/x86-64).
#
# laughing-man is a Vulkan + winit GUI app: it opens a window, captures a webcam
# (v4l2 on Linux), and renders on the GPU. A container therefore needs GPU, camera,
# display, and audio *passed through from the host* at run time — see podman-compose.yaml
# and the "Run" notes below. The image itself is just the built binary plus the Vulkan
# loader, an ICD (mesa/lavapipe as a software fallback), and the X11/Wayland/ALSA runtime libs.
#
# Path-dependency note: Cargo.toml depends on the sibling ../Aspire workspace by path
# (dsl, aspire, spirv-reader), and Aspire in turn on ../Barrel. Those live OUTSIDE this repo,
# so each is supplied as a named additional build context (`aspire`, `barrel`) rather than
# being part of the main context. Build from the repo root with:
#
#   podman build -t laughing-man:latest --build-context aspire=../Aspire --build-context barrel=../Barrel -f Containerfile .
#
# (podman-compose.yaml wires the same thing up via `additional_contexts`.)

# ---- Builder ---------------------------------------------------------------
# The toolchain and every build and runtime package come from shell.nix, so its Nix pins are the
# only source of package versions (rustc 1.100.0, as Cargo.toml's rust-version pins).
FROM docker.io/nixos/nix:2.31.5 AS builder
COPY shell.nix /etc/laughing-man-build/shell.nix
# Realise the shell in its own layer, so a source change does not download the toolchain again.
RUN nix-shell /etc/laughing-man-build/shell.nix --run "rustc --version && cmake --version && patchelf --version"

# Mirror the on-disk sibling layout so the ../Aspire path deps resolve unchanged.
# The `aspire` build context is the sibling Aspire repo; copy only what the path deps
# and their workspace resolution need (root manifest + crates), not examples/target.
WORKDIR /src/Aspire
COPY --from=aspire Cargo.toml Cargo.lock ./
COPY --from=aspire crates ./crates
# Aspire's workspace path-depends on ../Barrel/crates/barrel-client (lints inherit from Barrel's root).
WORKDIR /src/Barrel
COPY --from=barrel Cargo.toml Cargo.lock ./
COPY --from=barrel crates/barrel-client ./crates/barrel-client

WORKDIR /src/LaughingMan
COPY . .

# Release build of the runtime app only (default features: no bake/detect/integration_tests).
# --locked honours the committed Cargo.lock for a reproducible build.
RUN nix-shell /etc/laughing-man-build/shell.nix --run "cargo build --release --locked --bin laughing-man"

# ---- Runtime closure staging -----------------------------------------------
# The binary loads the Nix glibc through its interpreter and rpath. ash and winit dlopen the
# Vulkan/X11/Wayland libraries, so their dirs are added to the rpath (--shrink-rpath first drops
# mkShell's unused entries). Only ELF files and the data dirs they read are staged, not whole store
# paths: Mesa's full closure (all GL drivers, python, bash, coreutils) would put back a shell and ~1 GB.
# Seeds: the binary, every library in the dlopened dirs, and Mesa's x86 Vulkan drivers + layers.
RUN nix-shell /etc/laughing-man-build/shell.nix --run ' \
    set -euo pipefail; mkdir -p /closure /app /rootfs/usr/share/vulkan/icd.d /rootfs/usr/share/vulkan/implicit_layer.d; \
    bin=/app/laughing-man; cp target/release/laughing-man "$bin"; \
    patchelf --shrink-rpath "$bin"; patchelf --add-rpath "$LD_LIBRARY_PATH" "$bin"; \
    ldso=$(patchelf --print-interpreter "$bin"); vk=$MESA_DRIVERS/share/vulkan; \
    for drv in lvp radeon intel intel_hasvk nouveau virtio; do cp -L "$vk/icd.d/${drv}_icd.x86_64.json" /rootfs/usr/share/vulkan/icd.d/; done; \
    cp -L "$vk"/implicit_layer.d/*.json /rootfs/usr/share/vulkan/implicit_layer.d/; \
    seeds="$bin $(find $(echo "$LD_LIBRARY_PATH" | tr ":" " ") -maxdepth 1 -name "*.so*") \
        $(cat /rootfs/usr/share/vulkan/*/*.json | grep -o "/nix/store/[^\"]*\.so")"; \
    stage() { local p=$1 t; while :; do mkdir -p "/closure$(dirname "$p")"; cp -a "$p" "/closure$p"; \
        [ -L "$p" ] || break; t=$(readlink "$p"); case $t in /*) p=$t;; *) p=$(dirname "$p")/$t;; esac; done; }; \
    for s in $seeds; do \
        out=$("$ldso" --list "$s"); if echo "$out" | grep -q "not found"; then echo "$s: $out"; exit 1; fi; \
        stage "$s"; for d in $(echo "$out" | grep -o "/nix/store/[^ ]*"); do stage "$d"; done; \
    done; \
    roots=$(nix-store -qR $(echo "$LD_LIBRARY_PATH $MESA_DRIVERS" | tr ": " "\n\n" | grep -o "^/nix/store/[^/]*")); \
    for p in $(echo "$roots" | grep -E -- "-(xkeyboard-config|libx11|alsa-lib|libdrm)-[0-9]"); do \
        [ -d "$p/share" ] && mkdir -p "/closure$p" && cp -a "$p/share" "/closure$p/" && rm -rf "/closure$p/share/doc" "/closure$p/share/man"; true; \
    done; \
    mkdir -p "/closure$MESA_DRIVERS/share" && cp -a "$MESA_DRIVERS/share/drirc.d" "/closure$MESA_DRIVERS/share/"; \
    du -sh /closure'

# Fail the build here, not at launch, if a linked or dlopened library is missing from /closure.
# The runtime has no shell, so this check must run in the builder.
RUN nix-shell /etc/laughing-man-build/shell.nix --run ' \
    set -euo pipefail; bin=/app/laughing-man; \
    out="$("$(patchelf --print-interpreter "$bin")" --list "$bin")"; echo "$out"; \
    if echo "$out" | grep -q "not found"; then exit 1; fi; \
    for so in libvulkan.so.1 libxkbcommon.so.0 libxkbcommon-x11.so.0 libwayland-client.so.0 libX11.so.6 libX11-xcb.so.1 libxcb.so.1 libXrandr.so.2 libXi.so.6 libXcursor.so.1 libXinerama.so.1; do \
        hit=; for d in $(patchelf --print-rpath "$bin" | tr ":" " "); do [ -e "$d/$so" ] && { hit="$d/$so"; break; }; done; \
        [ -n "$hit" ] && [ -e "/closure$hit" ] || { echo "dlopen target $so not in closure"; exit 1; }; \
    done; \
    for path in $(cat /rootfs/usr/share/vulkan/*/*.json | grep -o "/nix/store/[^\"]*\.so"); do \
        [ -e "/closure$path" ] || { echo "Vulkan manifest target $path not in closure"; exit 1; }; done; \
    if find /closure -type f -path "*/bin/*" | grep -q .; then echo "executables staged:"; find /closure -path "*/bin/*"; exit 1; fi'

# ---- Runtime ---------------------------------------------------------------
# distroless/static: the binary brings its own Nix glibc, so no distro libc is needed. No shell.
FROM gcr.io/distroless/static-debian12:nonroot AS runtime

COPY --from=builder /closure/nix /nix
# Mesa's ICD and layer manifests, where the Vulkan loader searches by default.
COPY --from=builder /rootfs/ /
# ffmpeg-sidecar downloads ffmpeg beside the executable, so its directory is owned by nonroot.
COPY --from=builder --chown=65532:65532 /app/ /opt/laughing-man/

# nonroot is uid 65532. distroless has no `video` group: pass the host's GIDs through
# (`--group-add keep-groups`) so /dev/dri and /dev/video* stay accessible.
USER 65532:65532
WORKDIR /home/nonroot

ENTRYPOINT ["/opt/laughing-man/laughing-man"]
# No default CMD: pass flags at run time, e.g. `--list`, `--probe`, `--test-pattern`,
# or `--video /media/clip.mp4`. Bare `podman run …` opens the live webcam window.
