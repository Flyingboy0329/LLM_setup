"""Shared source-IP access guard for local / WSL2 NAT services (fail-closed against external LAN)."""
from __future__ import annotations

import ipaddress
import json
from pathlib import Path
import threading
import time
from typing import List, Optional, Tuple, Union

_ROOT = Path(__file__).resolve().parent.parent
_SETTINGS_PATH = _ROOT / "config" / "settings.json"
_CACHE_LOCK = threading.Lock()
_SETTINGS_CACHE: Tuple[int, bool] = (-1, False)
_WSL_NETS_CACHE: Tuple[float, List[Union[ipaddress.IPv4Network, ipaddress.IPv6Network]]] = (0.0, [])
_WSL_NETS_TTL_S = 30.0
_TAILSCALE_CGNAT = ipaddress.ip_network("100.64.0.0/10")
_TS_ACTIVE_CACHE: Tuple[float, bool] = (0.0, False)


def _read_lan_access_enabled() -> bool:
    global _SETTINGS_CACHE
    try:
        st = _SETTINGS_PATH.stat()
        mtime_ns = int(st.st_mtime_ns)
    except OSError:
        return False
    with _CACHE_LOCK:
        if _SETTINGS_CACHE[0] == mtime_ns:
            return _SETTINGS_CACHE[1]
    enabled = False
    try:
        with open(_SETTINGS_PATH, "r", encoding="utf-8-sig") as f:
            cfg = json.load(f)
        if isinstance(cfg, dict):
            enabled = bool(cfg.get("lan_access") or cfg.get("allow_lan_bind"))
    except Exception:
        enabled = False
    with _CACHE_LOCK:
        _SETTINGS_CACHE = (mtime_ns, enabled)
    return enabled


def _detect_wsl_networks() -> List[Union[ipaddress.IPv4Network, ipaddress.IPv6Network]]:
    """Return IPv4 networks attached to local WSL2/Hyper-V virtual adapters (cached 30s)."""
    global _WSL_NETS_CACHE
    now = time.monotonic()
    with _CACHE_LOCK:
        if now - _WSL_NETS_CACHE[0] < _WSL_NETS_TTL_S:
            return list(_WSL_NETS_CACHE[1])

    nets: List[Union[ipaddress.IPv4Network, ipaddress.IPv6Network]] = []
    try:
        import psutil  # type: ignore

        for if_name, addrs in psutil.net_if_addrs().items():
            low = if_name.lower()
            if "wsl" not in low:
                continue
            for a in addrs:
                if getattr(a, "family", None) == 2 and a.address and a.netmask:  # AF_INET
                    try:
                        nets.append(ipaddress.ip_network(f"{a.address}/{a.netmask}", strict=False))
                    except ValueError:
                        continue
    except Exception:
        nets = []

    with _CACHE_LOCK:
        _WSL_NETS_CACHE = (now, list(nets))
    return nets


def _has_active_tailscale_adapter() -> bool:
    """Return True if this host has an active Tailscale CGNAT (100.64.0.0/10) IPv4 address."""
    global _TS_ACTIVE_CACHE
    now = time.monotonic()
    with _CACHE_LOCK:
        if now - _TS_ACTIVE_CACHE[0] < _WSL_NETS_TTL_S:
            return _TS_ACTIVE_CACHE[1]
    found = False
    try:
        import psutil  # type: ignore

        for _if_name, addrs in psutil.net_if_addrs().items():
            for a in addrs:
                if getattr(a, "family", None) == 2 and a.address:
                    try:
                        ip = ipaddress.ip_address(a.address)
                        if ip in _TAILSCALE_CGNAT:
                            found = True
                            break
                    except ValueError:
                        continue
            if found:
                break
    except Exception:
        found = False
    with _CACHE_LOCK:
        _TS_ACTIVE_CACHE = (now, found)
    return found


def is_client_allowed(client_ip: Optional[str], *, allow_lan: Optional[bool] = None) -> bool:
    """Allow loopback always, WSL2 virtual subnet, active Tailscale mesh (100.64.0.0/10), and LAN only when lan_access=True."""
    lan_ok = _read_lan_access_enabled() if allow_lan is None else bool(allow_lan)
    if lan_ok:
        return True
    if not client_ip or not str(client_ip).strip():
        return False
    raw = str(client_ip).strip()
    try:
        addr = ipaddress.ip_address(raw)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if addr.is_loopback:
        return True
    if addr.version == 4 and addr in _TAILSCALE_CGNAT and _has_active_tailscale_adapter():
        return True
    for net in _detect_wsl_networks():
        if addr.version == net.version and addr in net:
            return True
    return False
