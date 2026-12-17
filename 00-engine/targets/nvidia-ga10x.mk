# Target profile: NVIDIA Ampere GA10x (SM86)
# Supported SKUs: RTX 3090, 3090 Ti, 3080 Ti, 3080 (10G/12G), 3070 Ti, 3070,
#                 3060 Ti, 3060, RTX A6000, A5000, A4500, A4000, NVIDIA A40.
# Status: PRODUCTION (verified bare-metal at 216+ tok/s Qwen3.5-35B-A3B & 711 tok/s Qwen3-0.6B)

TARGET_NAME       := nvidia-ga10x
GPU_VENDOR        := nvidia
GPU_ISA           := sm86
GPU_DRIVER        := nvidia_ga10x
GSP_FIRMWARE      ?= /lib/firmware/nvidia/610.43.02/gsp_ga10x.bin
BAREMETAL_DEFINES := -DQWEN35_ENGINE -DGPU_TARGET_GA10X
