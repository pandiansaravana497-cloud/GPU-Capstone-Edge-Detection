import unittest
from unittest import mock

import numpy as np

from tests.helpers import random_image
from edge_detection import gpu_info
from edge_detection.backend_base import BackendUnavailable
from edge_detection.backends import available_backends, get_backend, list_backends

GPU_STATUS = {"is_gpu": True, "reason": "ok", "device_name": "Fake Intel(R) UHD Graphics", "device_type": "GPU"}
CPU_DEVICE_STATUS = {"is_gpu": False, "device_name": "pocl CPU", "device_type": "CPU",
                     "reason": "Default OpenCL device 'pocl CPU' is of type CPU, not a GPU."}
NO_OPENCL_STATUS = {"is_gpu": False, "device_name": None, "device_type": None, "reason": "no OpenCL runtime"}


class GpuAvailabilityTests(unittest.TestCase):
    def test_report_has_expected_structure(self):
        rep = gpu_info.gpu_report()
        for key in ("system_gpus", "cuda", "opencl", "gpu_backend_available", "cuda_reference_buildable"):
            self.assertIn(key, rep)
        self.assertIsInstance(rep["gpu_backend_available"], bool)
        self.assertIn("reason", rep["opencl"])

    def test_cuda_not_available_without_nvidia_tools(self):
        with mock.patch("edge_detection.gpu_info.shutil.which", return_value=None):
            status = gpu_info.cuda_status()
        self.assertFalse(status["cuda_available"])
        self.assertEqual(status["nvidia_gpus"], [])
        self.assertIn("No NVIDIA GPU", status["reason"])

    def test_cuda_needs_both_gpu_and_nvcc(self):
        def fake_which(name):
            return "C:/fake/nvidia-smi.exe" if name == "nvidia-smi" else None
        with mock.patch("edge_detection.gpu_info.shutil.which", side_effect=fake_which), \
                mock.patch("edge_detection.gpu_info._run", return_value=(0, "NVIDIA RTX Fake, 555.00")):
            status = gpu_info.cuda_status()
        self.assertEqual(len(status["nvidia_gpus"]), 1)
        self.assertFalse(status["cuda_available"])          # nvcc missing
        self.assertIn("nvcc", status["reason"])

    def test_gpu_backend_is_unavailable_without_opencl(self):
        with mock.patch("edge_detection.gpu_info.opencl_status", return_value=NO_OPENCL_STATUS):
            ok, reason = get_backend("gpu").availability()
            self.assertFalse(ok)
            self.assertIn("no OpenCL", reason)
            with self.assertRaises(BackendUnavailable):
                get_backend("gpu").process(random_image())

    def test_opencl_cpu_device_is_never_reported_as_gpu(self):
        with mock.patch("edge_detection.gpu_info.opencl_status", return_value=CPU_DEVICE_STATUS):
            ok, reason = get_backend("opencv-opencl").availability()
            self.assertFalse(ok)
            self.assertIn("not a GPU", reason)
            self.assertEqual([b.name for b in available_backends("gpu")], [])

    def test_gpu_backend_becomes_available_only_for_a_gpu_device(self):
        with mock.patch("edge_detection.gpu_info.opencl_status", return_value=GPU_STATUS):
            backend = get_backend("gpu")
            self.assertTrue(backend.availability()[0])
            self.assertEqual(backend.kind, "gpu")
            self.assertIn("Fake Intel", backend.label())
            self.assertIn("GPU", backend.label())

    def test_cpu_backends_are_always_labelled_cpu(self):
        for name in ("numpy-cpu", "opencv-cpu"):
            backend = get_backend(name)
            self.assertEqual(backend.kind, "cpu")
            self.assertIn("[CPU]", backend.label())
            self.assertEqual(backend.process(random_image()).kind, "cpu")

    def test_umat_test_path_is_labelled_cpu_not_gpu(self):
        from edge_detection.backend_opencv import OpenCvOpenClBackend
        backend = OpenCvOpenClBackend(require_gpu=False)
        self.assertEqual(backend.kind, "cpu")
        self.assertEqual(backend.process(random_image()).kind, "cpu")

    def test_registry_matches_reality_on_this_machine(self):
        rep = gpu_info.gpu_report()
        names = {r["name"]: r for r in list_backends()}
        self.assertEqual(names["opencv-opencl"]["available"], rep["gpu_backend_available"])
        self.assertTrue(names["numpy-cpu"]["available"])
        self.assertTrue(names["opencv-cpu"]["available"])

    def test_unknown_backend_name_raises(self):
        with self.assertRaises(ValueError):
            get_backend("tensor-cores")

    @unittest.skipUnless(gpu_info.opencl_status()["is_gpu"], "No OpenCL GPU on this machine")
    def test_real_gpu_output_matches_cpu(self):
        img = random_image(120, 160, seed=21)
        gpu = get_backend("gpu").process(img)
        cpu = get_backend("opencv-cpu").process(img)
        self.assertEqual(gpu.kind, "gpu")
        self.assertLessEqual(int(np.abs(gpu.overlay_u8.astype(int) - cpu.overlay_u8).max()), 2)


if __name__ == "__main__":
    unittest.main()
