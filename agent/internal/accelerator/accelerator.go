// Package accelerator provides a vendor-agnostic AcceleratorProvider contract (Stage F1: Z02).
//
// Design invariants (per Z02):
//   - Abstracts NVIDIA CUDA, AMD ROCm, and Google TPU as first-class AcceleratorProvider adapters
//     with distinct discovery, container/runtime mount specs, and explicit runtime/hardware
//     compatibility declarations.
//   - TPU is modeled as a dedicated backend/slice provider — NEVER as a fake NVIDIA GPU label.
//   - Incompatible workload/hardware combinations (e.g. CUDA-only workload on AMD ROCm or TPU host)
//     are strictly rejected with ErrIncompatibleRuntime.
package accelerator

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"
)

// Vendor identifies an accelerator hardware family.
type Vendor string

const (
	VendorNVIDIA Vendor = "nvidia"
	VendorAMD    Vendor = "amd"
	VendorTPU    Vendor = "tpu"
)

// ErrIncompatibleRuntime indicates a workload runtime is unsupported on the host accelerator vendor.
var ErrIncompatibleRuntime = errors.New("workload runtime incompatible with host accelerator vendor")

// Device represents a single discovered accelerator device or TPU chip.
type Device struct {
	Vendor         Vendor            `json:"vendor"`
	Index          int               `json:"index"`
	UUID           string            `json:"uuid"`
	Model          string            `json:"model"`
	MemoryMB       int               `json:"memory_mb"`
	DriverOrFW     string            `json:"driver_or_fw,omitempty"`
	TopologyDomain string            `json:"topology_domain,omitempty"`
	Metadata       map[string]string `json:"metadata,omitempty"`
}

// RuntimeSpec describes container device mounts, flags, and environment variables for a vendor.
type RuntimeSpec struct {
	Vendor      Vendor            `json:"vendor"`
	DockerFlags []string          `json:"docker_flags,omitempty"`
	DevicePaths []string          `json:"device_paths,omitempty"`
	Env         map[string]string `json:"env,omitempty"`
}

// Provider is the vendor-agnostic port implemented per accelerator family (Z02).
type Provider interface {
	Vendor() Vendor
	SupportedRuntimes() []string
	SupportsRuntime(runtimeName string) bool
	Discover(ctx context.Context) ([]Device, error)
	BuildRuntimeSpec(runtimeName string, selected []Device) (RuntimeSpec, error)
}

func containsFold(list []string, target string) bool {
	t := strings.ToLower(strings.TrimSpace(target))
	for _, item := range list {
		if strings.ToLower(item) == t {
			return true
		}
	}
	return false
}

// NvidiaProvider manages NVIDIA CUDA GPUs via nvidia-smi & Docker --gpus.
type NvidiaProvider struct {
	DiscoverFn func(ctx context.Context) ([]Device, error)
}

func (p *NvidiaProvider) Vendor() Vendor { return VendorNVIDIA }

func (p *NvidiaProvider) SupportedRuntimes() []string {
	return []string{"cuda", "pytorch-cuda", "vllm-cuda", "blender-cycles-cuda"}
}

func (p *NvidiaProvider) SupportsRuntime(rt string) bool {
	return containsFold(p.SupportedRuntimes(), rt)
}

func (p *NvidiaProvider) Discover(ctx context.Context) ([]Device, error) {
	if p.DiscoverFn != nil {
		return p.DiscoverFn(ctx)
	}
	return nil, nil
}

func (p *NvidiaProvider) BuildRuntimeSpec(runtimeName string, selected []Device) (RuntimeSpec, error) {
	if !p.SupportsRuntime(runtimeName) {
		return RuntimeSpec{}, fmt.Errorf("%w: runtime %q on %s", ErrIncompatibleRuntime, runtimeName, p.Vendor())
	}
	ids := make([]string, 0, len(selected))
	for _, d := range selected {
		if d.Vendor != VendorNVIDIA {
			return RuntimeSpec{}, fmt.Errorf("device %s belongs to %s, expected nvidia", d.UUID, d.Vendor)
		}
		if d.UUID != "" {
			ids = append(ids, d.UUID)
		} else {
			ids = append(ids, strconv.Itoa(d.Index))
		}
	}
	joined := strings.Join(ids, ",")
	return RuntimeSpec{
		Vendor:      VendorNVIDIA,
		DockerFlags: []string{"--gpus", fmt.Sprintf("device=%s", joined)},
		Env:         map[string]string{"NVIDIA_VISIBLE_DEVICES": joined},
	}, nil
}

// AmdRocmProvider manages AMD ROCm GPUs via /dev/kfd + /dev/dri/renderD* and HIP_VISIBLE_DEVICES.
type AmdRocmProvider struct {
	DiscoverFn func(ctx context.Context) ([]Device, error)
}

func (p *AmdRocmProvider) Vendor() Vendor { return VendorAMD }

func (p *AmdRocmProvider) SupportedRuntimes() []string {
	return []string{"rocm", "pytorch-rocm", "vllm-rocm"}
}

func (p *AmdRocmProvider) SupportsRuntime(rt string) bool {
	return containsFold(p.SupportedRuntimes(), rt)
}

func (p *AmdRocmProvider) Discover(ctx context.Context) ([]Device, error) {
	if p.DiscoverFn != nil {
		return p.DiscoverFn(ctx)
	}
	return nil, nil
}

func (p *AmdRocmProvider) BuildRuntimeSpec(runtimeName string, selected []Device) (RuntimeSpec, error) {
	if !p.SupportsRuntime(runtimeName) {
		return RuntimeSpec{}, fmt.Errorf("%w: runtime %q on %s", ErrIncompatibleRuntime, runtimeName, p.Vendor())
	}
	indices := make([]string, 0, len(selected))
	devices := []string{"/dev/kfd"}
	for _, d := range selected {
		if d.Vendor != VendorAMD {
			return RuntimeSpec{}, fmt.Errorf("device %s belongs to %s, expected amd", d.UUID, d.Vendor)
		}
		indices = append(indices, strconv.Itoa(d.Index))
		devices = append(devices, fmt.Sprintf("/dev/dri/renderD%d", 128+d.Index))
	}
	joined := strings.Join(indices, ",")
	return RuntimeSpec{
		Vendor:      VendorAMD,
		DevicePaths: devices,
		Env: map[string]string{
			"HIP_VISIBLE_DEVICES":  joined,
			"ROCR_VISIBLE_DEVICES": joined,
		},
	}, nil
}

// TpuBackendProvider manages Google Cloud TPU chips/slices as a distinct backend (never an NVIDIA label).
type TpuBackendProvider struct {
	Topology   string // e.g. "2x2", "2x4"
	DiscoverFn func(ctx context.Context) ([]Device, error)
}

func (p *TpuBackendProvider) Vendor() Vendor { return VendorTPU }

func (p *TpuBackendProvider) SupportedRuntimes() []string {
	return []string{"jax-tpu", "pytorch-xla"}
}

func (p *TpuBackendProvider) SupportsRuntime(rt string) bool {
	return containsFold(p.SupportedRuntimes(), rt)
}

func (p *TpuBackendProvider) Discover(ctx context.Context) ([]Device, error) {
	if p.DiscoverFn != nil {
		return p.DiscoverFn(ctx)
	}
	return nil, nil
}

func (p *TpuBackendProvider) BuildRuntimeSpec(runtimeName string, selected []Device) (RuntimeSpec, error) {
	if !p.SupportsRuntime(runtimeName) {
		return RuntimeSpec{}, fmt.Errorf("%w: runtime %q on %s", ErrIncompatibleRuntime, runtimeName, p.Vendor())
	}
	paths := make([]string, 0, len(selected))
	for _, d := range selected {
		if d.Vendor != VendorTPU {
			return RuntimeSpec{}, fmt.Errorf("device %s belongs to %s, expected tpu", d.UUID, d.Vendor)
		}
		paths = append(paths, fmt.Sprintf("/dev/accel%d", d.Index))
	}
	topo := p.Topology
	if topo == "" {
		topo = fmt.Sprintf("%dx1", len(selected))
	}
	return RuntimeSpec{
		Vendor:      VendorTPU,
		DevicePaths: paths,
		Env: map[string]string{
			"TPU_VISIBLE_DEVICES":        fmt.Sprintf("0-%d", max(0, len(selected)-1)),
			"TPU_CHIPS_PER_HOST_BOUNDS":  topo,
			"PJRT_DEVICE":                "TPU",
		},
	}, nil
}

// Registry maps accelerator vendors to their concrete Provider adapters.
type Registry struct {
	providers map[Vendor]Provider
}

func NewRegistry(providers ...Provider) *Registry {
	r := &Registry{providers: make(map[Vendor]Provider, len(providers))}
	for _, p := range providers {
		r.providers[p.Vendor()] = p
	}
	return r
}

func (r *Registry) Get(vendor Vendor) (Provider, bool) {
	p, ok := r.providers[vendor]
	return p, ok
}

// ValidateCompatibility verifies a workload runtime is explicitly supported on the target vendor.
func (r *Registry) ValidateCompatibility(vendor Vendor, runtimeName string) error {
	p, ok := r.providers[vendor]
	if !ok {
		return fmt.Errorf("%w: unknown accelerator vendor %q", ErrIncompatibleRuntime, vendor)
	}
	if !p.SupportsRuntime(runtimeName) {
		return fmt.Errorf("%w: runtime %q is not supported on %s", ErrIncompatibleRuntime, runtimeName, vendor)
	}
	return nil
}
