# Target profile template — copy to targets/<vendor>-<arch>.mk
# Examples: targets/nvidia-gb20x.mk (RTX 5090 SM120), targets/amd-rdna3.mk (RX 7900 XTX gfx1100)

TARGET_NAME       := custom-gpu
GPU_VENDOR        := custom
GPU_ISA           := sm86
GPU_DRIVER        := template
GSP_FIRMWARE      ?=
BAREMETAL_DEFINES := -DQWEN35_ENGINE
