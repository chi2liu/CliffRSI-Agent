"""Multi-domain agent self-improvement benchmarks for CliffRSI-Agent (OpsFlow, PlanGrid, StreamCode)."""

from cliffrsi.benchmarks.opsflow import OpsFlowAdapter, build_opsflow_tasks
from cliffrsi.benchmarks.plangrid import PlanGridAdapter, build_plangrid_tasks
from cliffrsi.benchmarks.streamcode import StreamCodeAdapter, build_streamcode_tasks

__all__ = [
    "OpsFlowAdapter",
    "PlanGridAdapter",
    "StreamCodeAdapter",
    "build_opsflow_tasks",
    "build_plangrid_tasks",
    "build_streamcode_tasks",
]
