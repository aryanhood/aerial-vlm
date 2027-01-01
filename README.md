# AerialVLM

[![CI](https://github.com/aryanhood/aerial-vlm/actions/workflows/ci.yml/badge.svg)](https://github.com/aryanhood/aerial-vlm/actions/workflows/ci.yml)

Vision module of the [SkyCrew](https://github.com/aryanhood/aryanhood-skycrew-platform) platform. Turns drone images into incidents and maintenance work orders.

<p>
  <img src="assets/security_incident_triage.png" width="49%" alt="Security incident triage in the SkyCrew console" />
  <img src="assets/solar_thermal_triage.png" width="49%" alt="Solar thermal triage and CMMS work order" />
</p>

## Features

- Counts people and vehicles in restricted zones
- Flags changes since the last patrol
- Classifies solar and refinery faults
- Creates work orders for maintenance teams
- Runs on a single low-cost GPU (about 2 GB VRAM)

## Quick Start

```bash
pip install -e ".[dev,serve]"
uvicorn aerial_vlm.serve:app --port 8001
```

**Stack:** Python, Qwen2-VL, PyTorch, FastAPI

**License:** [MIT](LICENSE)
