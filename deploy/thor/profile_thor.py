"""Thor wrapper around analysis.profiling.run_profile (same 248-frame protocol as profile_orin.py): adds the Thor TensorRT / fp16
YOLO backends and SimLingo, then runs the same driver.
  python -m deploy.thor.profile_thor --model yolo11m_trt960 --runs cloud=DIR device=DIR --out OUT [--lat-n 200 --warmup 10]"""
import deploy.thor.backends  # noqa: F401  (patch make_backend)

if __name__ == "__main__":
    from analysis.profiling import run_profile
    run_profile.main()
