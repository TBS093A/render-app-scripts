package sysinfo

import "testing"

func TestParseNvidiaSMI(t *testing.T) {
	gpus := ParseNvidiaSMI("0, NVIDIA GeForce RTX 4090, 24564, 1200, 37\n1, Tesla T4, 15360, [N/A], [N/A]\n")
	if len(gpus) != 2 {
		t.Fatal(gpus)
	}
	a, b := gpus[0], gpus[1]
	if *a.Index != 0 || a.Name != "NVIDIA GeForce RTX 4090" || a.Memory != 24564 || *a.MemoryUsed != 1200 || *a.Utilization != 37 || a.Vendor != "nvidia" {
		t.Fatalf("%+v", a)
	}
	if b.Name != "Tesla T4" || b.Memory != 15360 || b.MemoryUsed != nil || b.Utilization != nil {
		t.Fatalf("%+v", b)
	}
}

func TestProcFiles(t *testing.T) {
	total, available := MemInfo("MemTotal:       32768000 kB\nMemFree: 1 kB\nMemAvailable:   16384000 kB\n")
	if total != 32768000 || available != 16384000 {
		t.Fatal(total, available)
	}
	busy, all := CPUTimes("cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 1 2 3\n")
	if busy != 150 || all != 1000 {
		t.Fatal(busy, all)
	}
}

func TestParseNvidiaSMIWithUUID(t *testing.T) {
	raw := "0, GPU-aaaa-0000, NVIDIA A100, 40960, 512, 12\n1, GPU-aaaa-0001, NVIDIA A100, 40960, 0, 0\n"
	gpus := ParseNvidiaSMI(raw)
	if len(gpus) != 2 {
		t.Fatalf("expected 2 GPUs, got %+v", gpus)
	}
	if gpus[0].UUID != "GPU-aaaa-0000" || gpus[0].Name != "NVIDIA A100" || gpus[0].Memory != 40960 || *gpus[0].MemoryUsed != 512 || *gpus[0].Utilization != 12 {
		t.Fatalf("unexpected GPU 0: %+v", gpus[0])
	}
	if gpus[1].UUID != "GPU-aaaa-0001" || *gpus[1].Index != 1 {
		t.Fatalf("unexpected GPU 1: %+v", gpus[1])
	}
}

func TestParseNvidiaSMIWithTemperatureAndPower(t *testing.T) {
	raw := "0, GPU-rtx-0000, NVIDIA GeForce RTX 4090, 24564, 8192, 78, 67, 285.45\n1, GPU-rtx-0001, NVIDIA GeForce RTX 4090, 24564, 512, 3, [N/A], [N/A]\n"
	gpus := ParseNvidiaSMI(raw)
	if len(gpus) != 2 {
		t.Fatalf("expected 2 GPUs, got %+v", gpus)
	}
	if gpus[0].TemperatureC == nil || *gpus[0].TemperatureC != 67.0 {
		t.Fatalf("expected 67.0C, got %+v", gpus[0].TemperatureC)
	}
	if gpus[0].PowerWatts == nil || *gpus[0].PowerWatts != 285.5 {
		t.Fatalf("expected 285.5W, got %+v", gpus[0].PowerWatts)
	}
	if gpus[1].TemperatureC != nil || gpus[1].PowerWatts != nil {
		t.Fatalf("expected nil sensors for [N/A], got temp=%v power=%v", gpus[1].TemperatureC, gpus[1].PowerWatts)
	}
}
