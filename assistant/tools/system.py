"""Host telemetry tool."""
import asyncio
import platform

import psutil

from .registry import ToolContext, tool


def collect_system_info() -> dict:
    info = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": psutil.cpu_count(),
        "cpu_percent": psutil.cpu_percent(interval=0.5),
        "memory": {
            "total_gb": round(psutil.virtual_memory().total / 1e9, 1),
            "available_gb": round(psutil.virtual_memory().available / 1e9, 1),
            "percent": psutil.virtual_memory().percent,
        },
        "disk": {
            "total_gb": round(psutil.disk_usage('/').total / 1e9, 1),
            "free_gb": round(psutil.disk_usage('/').free / 1e9, 1),
            "percent": psutil.disk_usage('/').percent,
        },
    }

    battery = psutil.sensors_battery() if hasattr(psutil, 'sensors_battery') else None
    if battery:
        info["battery"] = {
            "percent": round(battery.percent),
            "plugged_in": battery.power_plugged,
            "secs_left": battery.secsleft if battery.secsleft >= 0 else None,
        }
    return info


@tool(
    name="get_system_info",
    hint="информация о системе (CPU, память, диск, батарея)",
    description="Get system information (OS, CPU, memory, disk, battery)",
)
async def get_system_info(args: dict, ctx: ToolContext) -> dict:
    return await asyncio.to_thread(collect_system_info)
