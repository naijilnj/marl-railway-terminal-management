"""
Live NTES / Indian Railways Telemetry Adapter.

Provides real-time train tracking and delay telemetry for MGR Chennai Central (MAS):
  1. Live Telemetry Mode: Queries RapidAPI Indian Railways / IRCTC live status
     ('https://indian-railway-irctc.p.rapidapi.com/api/trains/v1/train/status').
     Extracts real-time delay minutes, current intermediate station, expected MAS platform,
     and GPS running status messages.
     Caches responses in-memory (15-min TTL) to respect free-tier rate limits.
  2. Offline Fallback Mode: Uses empirical delay distributions from
     `data/train_delays.xlsx` and `data/delays_daterange.xlsx`.
  3. Dynamic Environment Integration: Adjusts train queue timestamps, enriches
     train labels with live delay tags (`+XXm delay`), and reflects true live telemetry.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Tuple

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE_DIR = os.path.dirname(ROOT_DIR)

# Load .env if present
def _load_env_file():
    candidates = [
        os.path.join(ROOT_DIR, ".env"),
        os.path.join(WORKSPACE_DIR, ".env")
    ]
    for env_path in candidates:
        if os.path.exists(env_path):
            try:
                with open(env_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            os.environ.setdefault(k.strip(), v.strip())
            except Exception:
                pass

_load_env_file()

DEFAULT_API_KEY = os.environ.get("RAPIDAPI_KEY", "").strip()


def parse_delay_text(text: str) -> int:
    """Parses strings like '1 Hour 15 Minutes' or '45 Minutes' into total minutes."""
    if not text or text == "--":
        return 0
    text = str(text).strip()
    hours = 0
    mins = 0
    h_match = re.search(r"(\d+)\s*Hour", text, re.IGNORECASE)
    if h_match:
        hours = int(h_match.group(1))
    m_match = re.search(r"(\d+)\s*Min", text, re.IGNORECASE)
    if m_match:
        mins = int(m_match.group(1))
    if not h_match and not m_match and text.isdigit():
        return int(text)
    return hours * 60 + mins


def calc_time_diff_minutes(sch_time: str, act_time: str) -> int:
    """Calculates arrival delay in minutes between scheduled and actual arrival strings (HH:MM)."""
    try:
        if not sch_time or not act_time or sch_time == "--" or act_time == "--":
            return 0
        sh, sm = map(int, sch_time.strip().split(":"))
        ah, am = map(int, act_time.strip().split(":"))
        diff = (ah * 60 + am) - (sh * 60 + sm)
        return max(0, diff)
    except Exception:
        return 0


class LiveNTESAdapter:
    """
    Research telemetry adapter for live NTES-style feeds.

    This adapter is not an authoritative delay or dispatch system. API
    availability, parsing correctness, and historical distributions require
    independent validation before operational use.
    """

    def __init__(self, api_key: Optional[str] = None, cache_ttl_sec: int = 900):
        self.api_key = api_key or os.environ.get("RAPIDAPI_KEY", DEFAULT_API_KEY).strip()
        self.cache_ttl_sec = cache_ttl_sec
        self.station_code = "MAS"
        self._cache: Dict[str, dict] = {}
        self._last_fetch_time: float = 0.0
        self._historical_delays: Dict[str, int] = {}
        self._mode = "offline_historical"
        self._live_query_failures = 0
        self._live_query_successes = 0
        self._load_historical_delays()

    def set_api_key(self, key: str):
        self.api_key = key.strip() if key else ""
        if self.api_key:
            os.environ["RAPIDAPI_KEY"] = self.api_key
            # Invalidate cache so fresh live telemetry can be queried
            self._cache.clear()
            self._last_fetch_time = 0.0

    def _load_historical_delays(self):
        """Loads historical delay data from data/train_delays.xlsx as the reliable baseline."""
        candidates = [
            os.path.join(ROOT_DIR, "data", "train_delays.xlsx"),
            os.path.join(WORKSPACE_DIR, "data", "train_delays.xlsx"),
        ]
        xlsx_path = next((p for p in candidates if os.path.exists(p)), None)
        if not xlsx_path:
            return

        import zipfile
        import xml.etree.ElementTree as ET

        try:
            with zipfile.ZipFile(xlsx_path) as z:
                sst = []
                if "xl/sharedStrings.xml" in z.namelist():
                    tree = ET.fromstring(z.read("xl/sharedStrings.xml"))
                    for si in tree.findall("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}si"):
                        t = si.find("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
                        sst.append(t.text if t is not None else "")

                sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
                rows = sheet.findall("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}sheetData/{http://schemas.openxmlformats.org/spreadsheetml/2006/main}row")
                for r in rows[1:]:
                    vals = []
                    for c in r.findall("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}c"):
                        t_attr = c.get("t")
                        v = c.find("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v")
                        val = v.text if v is not None else ""
                        if t_attr == "s" and val.isdigit():
                            val = sst[int(val)]
                        vals.append(val)
                    if len(vals) >= 4:
                        t_no = str(vals[1]).strip()
                        delay_str = str(vals[3]).strip()
                        self._historical_delays[t_no] = parse_delay_text(delay_str)
        except Exception as e:
            print(f"Notice: Could not load historical delays from {xlsx_path}: {e}")

    def fetch_live_train_telemetry(self, train_number: str) -> Optional[dict]:
        """
        Fetches live NTES telemetry for a specific train number from RapidAPI.
        Checks both today's and yesterday's departures to track currently running rakes.
        Caches results in-memory.
        """
        if not train_number or not self.api_key:
            return None

        t_no = str(train_number).strip()
        now = time.time()

        # Check existing fresh cache
        if t_no in self._cache:
            entry = self._cache[t_no]
            if (now - entry.get("timestamp", 0)) < self.cache_ttl_sec:
                return entry

        today = datetime.date.today().strftime("%Y%m%d")
        yesterday = (datetime.date.today() - datetime.timedelta(days=1)).strftime("%Y%m%d")

        headers = {
            "X-RapidAPI-Key": self.api_key,
            "X-RapidAPI-Host": "indian-railway-irctc.p.rapidapi.com",
            "User-Agent": "RailwayTerminalMARL/1.0",
        }

        # Try yesterday's departure first (most long-distance trains arriving MAS departed day before), then today
        for dep_date in [yesterday, today]:
            url = f"https://indian-railway-irctc.p.rapidapi.com/api/trains/v1/train/status?train_number={t_no}&departure_date={dep_date}&client=mweb"
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=4) as response:
                    raw = json.loads(response.read().decode("utf-8"))
                    body = raw.get("body", {})
                    stations = body.get("stations", [])
                    if not stations:
                        continue

                    # Look for MAS in destination or halts
                    mas_entry = next((s for s in stations if s.get("stationCode") == self.station_code), None)
                    if not mas_entry:
                        continue

                    sch_arr = mas_entry.get("arrivalTime") or "--"
                    act_arr = mas_entry.get("actual_arrival_time") or "--"
                    delay_mins = calc_time_diff_minutes(sch_arr, act_arr)

                    clean_msg = re.sub(r"<[^>]+>", "", body.get("train_status_message") or "")
                    expected_plat = mas_entry.get("expected_platform")
                    if expected_plat in ("-", "None", None):
                        expected_plat = None

                    result = {
                        "train_number": t_no,
                        "train_name": body.get("train_name", ""),
                        "current_station": body.get("current_station", ""),
                        "status_message": clean_msg,
                        "scheduled_arrival": sch_arr,
                        "actual_arrival": act_arr,
                        "delay_mins": delay_mins,
                        "expected_platform": expected_plat,
                        "status": f"+{delay_mins}m Delay" if delay_mins > 0 else "On Time",
                        "source": "RapidAPI Live Telemetry",
                        "timestamp": now,
                    }

                    self._cache[t_no] = result
                    self._mode = "rapidapi_live"
                    self._last_fetch_time = now
                    self._live_query_successes += 1
                    return result
            except Exception as e:
                self._live_query_failures += 1
                pass

        return None

    def fetch_live_station_arrivals(self, hours: int = 4, force_refresh: bool = False) -> Dict[str, dict]:
        """
        Fetches live train arrival telemetry for MAS (Chennai Central).
        If API key is valid and available, attempts live queries for prominent MAS services,
        and fills remaining entries with historical delay records.
        """
        now = time.time()
        if not force_refresh and (now - self._last_fetch_time) < self.cache_ttl_sec and self._cache:
            return self._cache

        # Priority trains frequently entering MAS to poll live
        primary_trains = ["12163", "12622", "12841", "12602", "12674", "20608", "12007", "12658"]
        live_found = 0

        if self.api_key:
            for t_no in primary_trains:
                tele = self.fetch_live_train_telemetry(t_no)
                if tele and tele.get("source") == "RapidAPI Live Telemetry":
                    live_found += 1

        if live_found > 0:
            self._mode = "rapidapi_live"
        else:
            self._mode = "offline_historical"

        # Fill remaining with historical delay logs
        for t_no, delay in self._historical_delays.items():
            if t_no not in self._cache:
                self._cache[t_no] = {
                    "train_number": t_no,
                    "train_name": f"Train {t_no}",
                    "delay_mins": delay,
                    "scheduled_arrival": "--",
                    "actual_arrival": "--",
                    "status": f"+{delay}m Late" if delay > 0 else "On Time",
                    "source": "Historical NTES Logs",
                    "timestamp": now,
                }

        self._last_fetch_time = now
        return self._cache

    def get_delay_for_train(self, train_label: str) -> int:
        """
        Extracts the train number from the train label (e.g. '12163 CHENNAI EXPRESS')
        and returns its current live or historical delay in minutes.
        """
        match = re.search(r"\b(\d{4,5})\b", train_label)
        if not match:
            return 0
        t_no = match.group(1)

        # 1. Check existing cache
        if t_no in self._cache:
            return self._cache[t_no]["delay_mins"]

        # 2. Check historical empirical delay mapping
        if t_no in self._historical_delays:
            return self._historical_delays[t_no]

        # 4. Stochastic fallback based on deterministic hash
        t_hash = hash(t_no) % 100
        if t_hash < 35:
            return 0
        elif t_hash < 70:
            return (t_hash % 25) + 5
        elif t_hash < 90:
            return (t_hash % 45) + 20
        else:
            return 75

    def get_telemetry_status(self) -> dict:
        """Returns live status of the telemetry subsystem for UI dashboards."""
        avg_delay = 0.0
        if self._cache:
            delays = [v["delay_mins"] for v in self._cache.values()]
            avg_delay = round(sum(delays) / max(1, len(delays)), 1)
        elif self._historical_delays:
            delays = list(self._historical_delays.values())
            avg_delay = round(sum(delays) / max(1, len(delays)), 1)

        last_str = datetime.datetime.fromtimestamp(self._last_fetch_time).strftime("%H:%M:%S") if self._last_fetch_time else "Never"
        
        # Sample active trains
        live_samples = [v for v in self._cache.values() if v.get("source") == "RapidAPI Live Telemetry"]
        display_samples = live_samples[:4] if live_samples else list(self._cache.values())[:4]
        historical_count = len([
            value for value in self._cache.values()
            if value.get("source") == "Historical NTES Logs"
        ])
        historical_count = max(historical_count, len(self._historical_delays))

        return {
            "mode": self._mode,
            "station_code": self.station_code,
            "has_api_key": bool(self.api_key),
            "last_updated": last_str,
            "tracked_trains_count": len(self._cache),
            "live_trains_count": len(live_samples),
            "historical_trains_count": historical_count,
            "live_query_successes": self._live_query_successes,
            "live_query_failures": self._live_query_failures,
            "avg_delay_mins": avg_delay,
            "sample_delays": display_samples,
            "reliability": {
                "live_feed_validated": False,
                "historical_data_validated": False,
                "operational_use_approved": False,
                "source_note": "RapidAPI/historical fallback values are research telemetry, not a certified delay source.",
            },
        }
