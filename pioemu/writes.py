# Copyright 2021, 2022, 2023, 2024, 2025 Nathan Young
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class PinWrite:
    """
    A write to the pins by an OUT, MOV or SET instruction, before the pin mapping is applied.

    Attributes
    ----------
    data : int
        Data of the instruction, of which the least significant bit is for the first pin.
    uses_set_pins : bool
        Uses the pin mapping of SET instructions when True, or the one of OUT instructions when False.
    to_directions : bool
        Writes to the pin directions when True and to the pin values when False.
    """

    data: int
    uses_set_pins: bool = False
    to_directions: bool = False


@dataclass(frozen=True, kw_only=True)
class Writes:
    """
    What a state machine wrote to the parts that it shares with others during a clock cycle.

    This cannot be derived from its state, because writing the value that is already present matters
    when another state machine writes a different one at the same time. Please refer to the Pin Mapping
    (3.2.5) and IRQ Flags (3.2.6) sections within the RP2040 Datasheet for more details.

    Attributes
    ----------
    pin_values_mask : int
        Bit mask of the GPIO pins with a value that was written.
    pin_values : int
        Values written to these pins.
    pin_directions_mask : int
        Bit mask of the GPIO pins with a direction that was written.
    pin_directions : int
        Directions written to these pins.
    irq_flags_set : int
        Bit mask of the IRQ flags that were set.
    irq_flags_cleared : int
        Bit mask of the IRQ flags that were cleared.
    """

    pin_values_mask: int = 0
    pin_values: int = 0
    pin_directions_mask: int = 0
    pin_directions: int = 0
    irq_flags_set: int = 0
    irq_flags_cleared: int = 0


NO_WRITES = Writes()
