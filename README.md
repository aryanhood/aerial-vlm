# AerialVLM

[![CI](https://github.com/aryanhood/aerial-vlm/actions/workflows/ci.yml/badge.svg)](https://github.com/aryanhood/aerial-vlm/actions/workflows/ci.yml)

Vision module of the [SkyCrew](https://github.com/aryanhood/aryanhood-skycrew-platform) platform. Turns drone images into incidents and maintenance work orders.

![Incident triage in the SkyCrew console](https://raw.githubusercontent.com/aryanhood/aryanhood-skycrew-platform/main/assets/map_satellite_overview.png)

## Features

- Counts people and vehicles in restricted zones
- Flags changes since the last patrol
- Classifies solar and refinery faults
- Creates work orders for maintenance teams
- Runs on a single low-cost GPU (about 2 GB)

## Quick Start

```bash
pip install -e ".[dev]"
uvicorn aerial_vlm.serve:app --port 8001
```

**Stack:** Python, Qwen2-VL, PyTorch, FastAPI

**License:** [MIT](LICENSE)
