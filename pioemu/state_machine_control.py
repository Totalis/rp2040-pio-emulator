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

from .replacement import replace


@dataclass(frozen=True, kw_only=True)
class StateMachineControl:
    """
    What the processor controls for each state machine of a PIO block, including its clock divider.

    Attributes
    ----------
    enabled : bool
        Indicates if the state machine runs its program.
    clock_divider : float
        Divider in effect once the current period has ended. It has eight fractional bits and is
        rounded to the nearest value.
    clocked_at : int
        Cycle of the system clock during which the state machine gets clocked next. An earlier one than
        the current one has the same meaning as the current one.
    clock_fraction : int
        Sum of the fractional parts, in 1/256.
    clock_extended : bool
        Indicates if the next period is a cycle longer, because of the fractional parts.
    direct_opcode : int, optional
        Instruction supplied by the processor, which has yet to be completed.
    restarting : bool
        Indicates if the state machine is idle during the current cycle because of a restart.
    clearing_fifos : bool
        Indicates if both FIFOs get emptied at the end of the current cycle.
    """

    enabled: bool = True
    clock_divider: float = 1
    clocked_at: int = 0
    clock_fraction: int = 0
    clock_extended: bool = False
    direct_opcode: int | None = None
    restarting: bool = False
    clearing_fifos: bool = False

    def __post_init__(self) -> None:
        if not 1 <= self.clock_divider <= 65536:
            raise ValueError("clock_divider requires a value between 1 and 65536")

    def restart_clock_divider(self, clock: int) -> "StateMachineControl":
        """Skips the given cycle of the system clock and begins a new period with the one after it."""

        return replace(
            self, clocked_at=clock + 1, clock_fraction=0, clock_extended=False
        )

    def is_clocked(self, clock: int) -> bool:
        """Determines if the clock divider lets the state machine run during the given cycle."""

        return clock >= self.clocked_at

    def advance_clock(self, clock: int) -> "StateMachineControl":
        """
        Completes the given cycle of the system clock.

        A period that begins uses the divider at that time. Whether it is a cycle longer has been
        determined during the previous one, so the first two periods leave out the fractional part.
        This was measured on the RP2040. Please refer to the Clock Dividers section (3.5.5) within its
        datasheet for more details.
        """

        if clock < self.clocked_at or (
            self.clock_divider == 1 and not self.clock_extended
        ):
            return self

        divider = round(self.clock_divider * 256)
        fraction = self.clock_fraction + (divider & 0xFF)

        return replace(
            self,
            clocked_at=clock + (divider >> 8) + self.clock_extended,
            clock_fraction=fraction & 0xFF,
            clock_extended=fraction > 0xFF,
        )
