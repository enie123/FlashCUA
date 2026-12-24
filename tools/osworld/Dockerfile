# QEMU and libguestfs for the OSWorld harness, so that nothing has to be installed on the machine itself.
FROM ubuntu:noble
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      qemu-system-x86 qemu-system-modules-opengl dbus qemu-utils ovmf libguestfs-tools linux-image-virtual isc-dhcp-client genisoimage libatomic1 unzip curl ca-certificates git ffmpeg \
      python3 python3-venv openssh-client iproute2 procps libgl1 libglib2.0-0 \
 && chmod 0644 /boot/vmlinuz-* && rm -rf /var/lib/apt/lists/*
