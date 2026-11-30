"""Planetocentric latitude, positive-east longitude and a spherical nadir camera."""
from math import cos, pi, sin

import numpy as np

from mineral.config import CAMERA_RESOLUTION, FOCAL_LENGTH_MM, PIXEL_PITCH_UM, RADIUS_M

METRES_PER_DEGREE = pi * RADIUS_M / 180
FOCAL_PX = FOCAL_LENGTH_MM * 1000 / PIXEL_PITCH_UM


def delta_lon(lon, origin):
    return (lon - origin + 180) % 360 - 180


def panel_id(lon, lat):
    if not -10 <= lat <= 10:
        return None
    return int((lon % 360) // 18) + 20 * (lat >= 0)


def panel_bounds(panel):
    col, row = panel % 20, panel // 20
    return col * 18, row * 10 - 10, (col + 1) * 18, row * 10


def adjacent(panel):
    col = panel % 20
    return tuple(sorted(y * 20 + (col + dx) % 20
                        for y in range(2) for dx in (-1, 0, 1)
                        if y * 20 + (col + dx) % 20 != panel))


def local_panels(lon, lat):
    home = panel_id(lon, lat)
    if home is None:
        return ()
    def distance(panel):
        west, south, east, north = panel_bounds(panel)
        dx = max(0, abs(delta_lon(lon, (west + east) / 2)) - 9)
        dy = max(south - lat, lat - north, 0)
        return (dx * cos(np.deg2rad(lat)))**2 + dy**2, panel
    return (home, *sorted(adjacent(home), key=distance)[:3])


def panel_metadata():
    return [{"id": p, "name": f"{'N' if p >= 20 else 'S'}{p % 20:02d}",
             "bounds": panel_bounds(p), "neighbours": adjacent(p)} for p in range(40)]


def surface_error_m(lon, lat, lon2, lat2):
    a, b, dl = np.deg2rad([lat, lat2, delta_lon(lon2, lon)])
    q = np.sin((a-b)/2)**2 + np.cos(a) * np.cos(b) * np.sin(dl/2)**2
    return float(2 * RADIUS_M * np.arcsin(np.sqrt(np.clip(q, 0, 1))))


def focal_pixels(size):
    return FOCAL_PX * size / CAMERA_RESOLUTION


def gsd_m(altitude_km, size=CAMERA_RESOLUTION):
    return 1000 * altitude_km / focal_pixels(size)


def ray_geography(x, y, lon, lat, altitude_km, size=CAMERA_RESOLUTION, yaw_rad=0):
    """Intersect pixel-centred nadir rays with the lunar sphere."""
    centre = (size - 1) / 2
    u, v = (np.asarray(x) - centre) / focal_pixels(size), (centre - np.asarray(y)) / focal_pixels(size)
    east = u * cos(yaw_rad) - v * sin(yaw_rad)
    north = u * sin(yaw_rad) + v * cos(yaw_rad)
    orbit = RADIUS_M + altitude_km * 1000
    q = 1 + east**2 + north**2
    depth = (orbit**2 - RADIUS_M**2) / (orbit + np.sqrt(orbit**2 - q * (orbit**2 - RADIUS_M**2)))
    vertical = orbit - depth
    phi = np.deg2rad(lat)
    local_x = vertical * np.cos(phi) - depth * north * np.sin(phi)
    local_y = depth * east
    local_z = vertical * np.sin(phi) + depth * north * np.cos(phi)
    return lon + np.rad2deg(np.arctan2(local_y, local_x)), np.rad2deg(np.arctan2(local_z, np.hypot(local_x, local_y)))


def footprint(lon, lat, altitude_km, yaw_rad=0):
    z = CAMERA_RESOLUTION - 0.5
    a, b = ray_geography([-.5,z,z,-.5,-.5], [-.5,-.5,z,z,-.5],
                         lon, lat, altitude_km, yaw_rad=yaw_rad)
    return np.column_stack((a, b)).tolist()


def footprint_panels(polygon):
    xy = np.asarray(polygon, dtype=np.float32)
    def intersects(panel):
        import cv2
        a, b, c, d = panel_bounds(panel)
        offset = 360 * round((float(xy[:, 0].mean()) - (a+c)/2) / 360)
        rect = np.array([[a+offset,b],[c+offset,b],[c+offset,d],[a+offset,d]], dtype=np.float32)
        area, _ = cv2.intersectConvexConvex(xy[:-1], rect)
        return area > 0
    return [p for p in range(40) if intersects(p)]


def tangent(lon_lat, lon, lat, altitude_km):
    """Convert known points to the exact spherical camera tangent plane at a trial pose."""
    dlon = np.deg2rad(delta_lon(lon_lat[:,0],lon))
    phi = np.deg2rad(lon_lat[:,1])
    phi0 = np.deg2rad(lat)
    x = np.cos(phi)*np.cos(dlon)
    y = np.cos(phi)*np.sin(dlon)
    z = np.sin(phi)
    up = x*np.cos(phi0)+z*np.sin(phi0)
    north = z*np.cos(phi0)-x*np.sin(phi0)
    h = altitude_km*1000
    factor = RADIUS_M*h/(h+RADIUS_M*(1-up))
    return np.column_stack((y,-north))*factor[:,None]


def estimate_pose(query, geographic, size, anchor, weights=None):
    """Fit a pose to descriptor matches without a spatial acceptance test."""
    if len(query) < 2:
        return None
    west, south, east, north = panel_bounds(anchor)
    lon, lat = (west+east)/2, (south+north)/2
    relative = query.astype("f8") - (size-1)/2
    points = relative[:,0] + 1j*relative[:,1]
    weights = np.ones(len(points)) if weights is None else weights
    weights = weights / weights.sum()
    centre = np.dot(weights,points)
    centred = points-centre
    weighted = centred*weights
    spread = np.vdot(weighted,centred).real
    if spread == 0:
        return None

    east_m = delta_lon(geographic[:,0],lon)*METRES_PER_DEGREE*np.cos(np.deg2rad(lat))
    south_m = (lat-geographic[:,1])*METRES_PER_DEGREE
    target = east_m + 1j*south_m
    for _ in range(3):
        mean = np.dot(weights,target)
        scale = np.vdot(weighted,target-mean)/spread
        offset = mean-scale*centre
        altitude = abs(scale)*focal_pixels(size)/1000
        if not np.isfinite(altitude) or altitude == 0:
            return None
        lon = (lon+offset.real/(METRES_PER_DEGREE*np.cos(np.deg2rad(lat))))%360
        lat -= offset.imag/METRES_PER_DEGREE
        if not -90 < lat < 90:
            return None
        projected = tangent(geographic,lon,lat,altitude)
        target = projected[:,0]+1j*projected[:,1]

    yaw = -float(np.angle(scale))
    with np.errstate(invalid="ignore"):
        corners = footprint(lon,lat,altitude,yaw)
    return {"lon":float(lon),"lat":float(lat),"altitude_km":float(altitude),
            "footprint":corners if np.isfinite(corners).all() else None,
            "yaw_deg":float(np.rad2deg(yaw)),
            "rmse_m":float(np.sqrt(np.mean(np.abs(points*scale-target)**2)))}
