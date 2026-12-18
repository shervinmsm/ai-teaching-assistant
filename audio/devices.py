"""Discover Windows audio input and output devices with sounddevice."""

from dataclasses import dataclass
from typing import Any

import sounddevice as sd


@dataclass(frozen=True)
class AudioDevice:
    """A selectable audio device and the label shown in the interface."""

    index: int
    label: str


@dataclass(frozen=True)
class AudioDevices:
    """Available input/output devices and the system's default selections."""

    inputs: tuple[AudioDevice, ...]
    outputs: tuple[AudioDevice, ...]
    default_input: int | None
    default_output: int | None


def query_audio_devices() -> AudioDevices:
    """Return devices capable of input or output, along with system defaults."""
    host_apis = sd.query_hostapis()
    devices: list[dict[str, Any]] = sd.query_devices()
    default_input, default_output = sd.default.device
    inputs: list[AudioDevice] = []
    outputs: list[AudioDevice] = []

    for index, device in enumerate(devices):
        host_api_index = int(device["hostapi"])
        if 0 <= host_api_index < len(host_apis):
            host_api_name = str(host_apis[host_api_index]["name"])
        else:
            host_api_name = f"Host API {host_api_index}"
        if host_api_name.startswith("Windows "):
            host_api_name = host_api_name.removeprefix("Windows ")
        device_name = str(device["name"])

        if int(device["max_input_channels"]) > 0:
            default_label = " - Windows default" if index == default_input else ""
            inputs.append(
                AudioDevice(
                    index=index,
                    label=f"{device_name}{default_label} ({host_api_name})",
                )
            )
        if int(device["max_output_channels"]) > 0:
            default_label = " - Windows default" if index == default_output else ""
            outputs.append(
                AudioDevice(
                    index=index,
                    label=f"{device_name}{default_label} ({host_api_name})",
                )
            )

    return AudioDevices(
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        default_input=default_input if default_input >= 0 else None,
        default_output=default_output if default_output >= 0 else None,
    )
