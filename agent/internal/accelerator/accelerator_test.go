package accelerator

import (
	"context"
	"errors"
	"testing"
)

func TestZ02VendorAgnosticProvidersAndCompatibilityGate(t *testing.T) {
	nv := &NvidiaProvider{
		DiscoverFn: func(_ context.Context) ([]Device, error) {
			return []Device{{Vendor: VendorNVIDIA, Index: 0, UUID: "GPU-1111", Model: "RTX 4090", MemoryMB: 24576}}, nil
		},
	}
	amd := &AmdRocmProvider{
		DiscoverFn: func(_ context.Context) ([]Device, error) {
			return []Device{{Vendor: VendorAMD, Index: 0, UUID: "AMD-MI300X-0", Model: "MI300X", MemoryMB: 196608}}, nil
		},
	}
	tpu := &TpuBackendProvider{
		Topology: "2x2",
		DiscoverFn: func(_ context.Context) ([]Device, error) {
			return []Device{
				{Vendor: VendorTPU, Index: 0, UUID: "TPU-v5e-0", Model: "v5e", MemoryMB: 16384},
				{Vendor: VendorTPU, Index: 1, UUID: "TPU-v5e-1", Model: "v5e", MemoryMB: 16384},
			}, nil
		},
	}
	reg := NewRegistry(nv, amd, tpu)

	// NVIDIA accepts pytorch-cuda, rejects jax-tpu
	nvDevs, err := nv.Discover(context.Background())
	if err != nil || len(nvDevs) != 1 {
		t.Fatalf("nvidia discover failed: %v", err)
	}
	nvSpec, err := nv.BuildRuntimeSpec("pytorch-cuda", nvDevs)
	if err != nil {
		t.Fatalf("nvidia spec failed: %v", err)
	}
	if nvSpec.Env["NVIDIA_VISIBLE_DEVICES"] != "GPU-1111" {
		t.Fatalf("unexpected nvidia env: %+v", nvSpec.Env)
	}
	if err := reg.ValidateCompatibility(VendorNVIDIA, "jax-tpu"); !errors.Is(err, ErrIncompatibleRuntime) {
		t.Fatalf("expected ErrIncompatibleRuntime for jax-tpu on nvidia, got %v", err)
	}

	// AMD ROCm mounts /dev/kfd + /dev/dri/renderD128 and rejects CUDA-only workloads
	amdDevs, _ := amd.Discover(context.Background())
	amdSpec, err := amd.BuildRuntimeSpec("pytorch-rocm", amdDevs)
	if err != nil {
		t.Fatalf("amd spec failed: %v", err)
	}
	if len(amdSpec.DevicePaths) != 2 || amdSpec.DevicePaths[0] != "/dev/kfd" || amdSpec.Env["HIP_VISIBLE_DEVICES"] != "0" {
		t.Fatalf("unexpected amd spec: %+v", amdSpec)
	}
	if _, err := amd.BuildRuntimeSpec("pytorch-cuda", amdDevs); !errors.Is(err, ErrIncompatibleRuntime) {
		t.Fatalf("expected ErrIncompatibleRuntime for cuda on amd, got %v", err)
	}

	// TPU uses distinct backend mounts (/dev/accel*) and PJRT_DEVICE=TPU, rejecting CUDA/ROCm
	tpuDevs, _ := tpu.Discover(context.Background())
	tpuSpec, err := tpu.BuildRuntimeSpec("jax-tpu", tpuDevs)
	if err != nil {
		t.Fatalf("tpu spec failed: %v", err)
	}
	if tpuSpec.Env["PJRT_DEVICE"] != "TPU" || tpuSpec.Env["TPU_CHIPS_PER_HOST_BOUNDS"] != "2x2" {
		t.Fatalf("unexpected tpu spec: %+v", tpuSpec)
	}
	if _, err := tpu.BuildRuntimeSpec("vllm-cuda", tpuDevs); !errors.Is(err, ErrIncompatibleRuntime) {
		t.Fatalf("expected ErrIncompatibleRuntime for vllm-cuda on tpu, got %v", err)
	}
}
