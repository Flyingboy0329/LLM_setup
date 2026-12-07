# CPU Package telemetry repair — 2026-11-01 (Asia/Taipei)

## Local investigation

- Two LibreHardwareMonitor processes were found: PID 49852 and PID 56380.
- `netsh http show servicestate` associated PID 56380 with `D:\LibreHardwareMonitor\LibreHardwareMonitor.exe` and the active registration `HTTP://+:8085/`.
- Executable file version: `0.9.6.0`; product version: `0.9.6+3d331e3370efb858411f19511373eff65a218701`.
- `Get-CimClass -Namespace root/LibreHardwareMonitor` failed with `0x8004100e` (invalid namespace). Installing Python WMI packages does not establish that provider.
- The responding local homepage identified itself as “Libre Hardware Monitor - Web Version”. Its actual `js/ohm_web.js` requested `data.json`; the endpoint was discovered from that script, rather than assumed.
- `http://127.0.0.1:8085/data.json` returned a `Children` tree with root `Text: Sensor`. CPU hardware: `13th Gen Intel Core i5-13600K`, `HardwareId: /intelcpu/0`, `ImageURL: images_icon/cpu.png`.
- The actual package temperature node had `Text: CPU Package`, `Type: Temperature`, `SensorId: /intelcpu/0/temperature/16`, and `Value` formatted as `65.0 °C` in one sample.
- Another node also named CPU Package had `Type: Power`, `SensorId: /intelcpu/0/power/0`, and a value in watts. It must not qualify.

## Implementation

`gui/app_window.py` now reads the verified loopback HTTP endpoint on Windows. It checks the CPU hardware identity, exact package sensor ID, temperature type, exact name, and Celsius unit. Missing, invalid, zero or ambiguous readings produce `None` and the existing widget displays `N/A`. No load or power calculation is used.

Requests bypass proxies, refuse redirects, have a 0.6-second socket timeout, request no caching, and limit the JSON response to 2 MiB. CPU polling runs about every 1.5–1.7 seconds in the existing telemetry worker; it does not run on the GUI thread. A failed poll replaces the old reading with `None` and subsequent polls retry automatically. Other telemetry retains its existing loop. The last successful sample is held only until the next scheduled CPU poll; service loss is therefore detected on that poll plus request time. A synchronous HTTP request may delay one worker iteration by up to its timeout; the GUI event loop remains free.

The non-Windows psutil path is retained. Windows no longer repeatedly queries the absent WMI provider. `ThermoMeter`, GPU/RAM collection, model/server/MCP/network business functions were not changed. AST comparison with the pre-repair file showed only two existing definitions changed: `read_cpu_package_temperature` and `TelemetryThread`.

## Validation

- `python -m unittest discover -s tests -v`: 11 tests passed.
- `python -m py_compile gui/app_window.py`: passed.
- Unit tests cover exact sensor identity and unit rejection, exclusion of power/Core Max/socket readings, timeout/failure clearing and recovery, redirect refusal, CPU polling cadence with continued GPU/RAM emissions, original threshold boundaries, and temperature painting.
- These unit failure/recovery cases use controlled inputs. They are not evidence of a real LibreHardwareMonitor shutdown/restart.
- An actual live verification panel used the production `TelemetryThread`, `MidnightDashboardWindow.update_telemetry`, `ThermoMeter`, `RingMeter`, and `RamTankMeter`. It did not initialize model startup or adoption logic. Actual CPU Package readings were displayed, e.g. 61/62/58/72 °C across successive samples. GPU0 VRAM was about 90.5%, GPU1 about 70.2%; GPU temperatures about 44/40 °C; RAM about 70.6%. These were real hardware readings, not fixtures.
- Timestamped actual telemetry is recorded in `cpu_temperature_live_verification.jsonl` at the workspace root.
- Native LibreHardwareMonitor window inspection succeeded, but automated interaction with its sensor tree did not move it. A visual comparison with its CPU Package row has not been completed; the live values were verified against its HTTP sensor source.
- Real application exit/restart was performed by the user and observed in the same running verification panel. At `09:40:55.165660+08:00`, CPU became `null` (`N/A`) following a connection reset. Process inspection confirmed HTTP-serving PID 56380 had exited while the other non-serving process remained. At `09:41:34.993749+08:00`, CPU automatically recovered to `65.0 °C`; process inspection found a new LibreHardwareMonitor PID 102844. The user confirmed it had been reopened. GPU0/GPU1/RAM remained populated through the interruption. These are actual hardware/service observations, not simulated failure cases.

## Limits

- This repair is intentionally bound to the actual verified local installation: port 8085, 13600K hardware identity, and package sensor `/intelcpu/0/temperature/16`. Changing the port, CPU label, Celsius setting, sensor identity or JSON schema requires revalidation; mismatches safely yield `N/A`.
- LibreHardwareMonitor must keep its Web Server enabled. Its existing wildcard listener configuration was inspected, not changed; this client connects only to 127.0.0.1.
- The JSON has no reliable sample timestamp, so it cannot independently detect a provider that continues serving internally frozen measurements. Connection loss and invalid/missing sensor values do clear the reading.
- The packaged `.exe` was not rebuilt. Run the edited Python source to use this change; an existing packaged executable still contains its original implementation.
