"""Shared geospatial utilities (straight-line Haversine and road-factor estimates)."""

import numpy as np
import config

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    """Compute straight-line Haversine distance in km. Works with scalars or numpy arrays."""
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def haversine_matrix_km(lats1: np.ndarray, lons1: np.ndarray, lats2: np.ndarray, lons2: np.ndarray) -> np.ndarray:
    """Compute pairwise Haversine distance matrix (len(lats1) x len(lats2)) in km."""
    return haversine_km(
        lats1[:, None],
        lons1[:, None],
        lats2[None, :],
        lons2[None, :],
    )


def road_distance_km(straight_km):
    """Apply SIMULATED road circuity multiplier (straight line x ROAD_DETOUR_FACTOR)."""
    return straight_km * config.ROAD_DETOUR_FACTOR


def shift_coordinates_km(lats: np.ndarray, lons: np.ndarray, distance_km: float, bearing_rad: float):
    """Displace coordinates by distance_km along bearing_rad (used in evacuation simulation)."""
    dlat_deg = (distance_km * np.cos(bearing_rad)) / 111.32
    cos_lat = np.clip(np.cos(np.radians(lats)), 0.1, 1.0)
    dlon_deg = (distance_km * np.sin(bearing_rad)) / (111.32 * cos_lat)
    return lats + dlat_deg, lons + dlon_deg
