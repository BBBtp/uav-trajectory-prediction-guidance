from __future__ import annotations

import numpy as np


def saturate_control(raw_value: float, limit: float) -> tuple[float, bool]:
    """Ограничивает управляющее воздействие и возвращает флаг насыщения."""
    limited = float(np.clip(raw_value, -limit, limit))
    return limited, bool(not np.isclose(raw_value, limited))


def tracking_loss_reason(
    command_azimuth: float,
    command_elevation: float,
    tracking_sector_azimuth: float,
    tracking_sector_elevation: float,
) -> str:
    """Возвращает диагностическую причину потери сопровождения."""
    azimuth_out = abs(command_azimuth) > tracking_sector_azimuth
    elevation_out = abs(command_elevation) > tracking_sector_elevation
    if azimuth_out and elevation_out:
        return "azimuth_and_elevation_out_of_sector"
    if azimuth_out:
        return "azimuth_out_of_sector"
    if elevation_out:
        return "elevation_out_of_sector"
    return "none"

