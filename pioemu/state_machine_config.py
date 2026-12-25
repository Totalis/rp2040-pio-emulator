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
class StateMachineConfig:
    """
    Settings of a single state machine, which correspond to its registers within the hardware. Please
    refer to emulate() for a description of each one.
    """

    auto_pull: bool = False
    auto_push: bool = False
    pull_threshold: int = 32
    push_threshold: int = 32
    fifo_join_tx: bool = False
    fifo_join_rx: bool = False
    shift_isr_right: bool = True
    shift_osr_right: bool = True
    in_base: int = 0
    out_base: int = 0
    out_count: int = 32
    set_base: int = 0
    set_count: int = 5
    side_set_base: int = 0
    side_set_count: int = 0
    side_set_opt: bool = False
    side_set_pindirs: bool = False
    jmp_pin: int = 0
    status_sel: int = 0
    status_n: int = 0
    wrap_target: int = 0
    wrap_top: int | None = None

    # The following are not used by emulate(). It takes an initial_state instead of the address of the
    # first instruction, and has slow_clock in place of the clock divider.
    start: int = 0
    clock_divider: float = 1

    def __post_init__(self):
        limits = {
            "pull_threshold": (1, 32),
            "push_threshold": (1, 32),
            "in_base": (0, 31),
            "out_base": (0, 31),
            "out_count": (0, 32),
            "set_base": (0, 31),
            "set_count": (0, 5),
            "side_set_count": (0, 4 if self.side_set_opt else 5),
            "status_sel": (0, 1),
            "status_n": (0, 15),
            "start": (0, 31),
            "clock_divider": (1, 65536),
        }

        for name, (minimum, maximum) in limits.items():
            if not minimum <= getattr(self, name) <= maximum:
                raise ValueError(f"invalid value for keyword argument: '{name}'")

    def is_clocked(self, clock: int) -> bool:
        """
        Determines if the state machine runs during the given cycle of the system clock, with its clock
        divider having been restarted at zero.

        The divider has eight fractional bits and is rounded to the nearest value. A state machine
        runs during the first cycle, and once more after the integer part of the divider. The
        fractional part only adds up from then on. This was measured on the RP2040. Please refer to the
        Clock Dividers section (3.5.5) within its datasheet for more details.
        """

        divider = round(self.clock_divider * 256)

        if divider == 256 or clock == 0:
            return True

        clock -= divider >> 8

        if clock < 0:
            return False

        periods = -(-clock * 256 // divider)  # Rounded up

        return periods * divider // 256 == clock

    @property
    def transmit_fifo_depth(self) -> int:
        """Number of words that fit in the transmit FIFO, see receive_fifo_depth."""

        if self.fifo_join_rx:
            return 0

        return 8 if self.fifo_join_tx else 4

    @property
    def receive_fifo_depth(self) -> int:
        """
        Number of words that fit in the receive FIFO. Joining the FIFOs gives all of the storage to
        one of them. Please refer to the FIFO Joining section (3.5.3) within the RP2040 Datasheet for
        more details.
        """

        if self.fifo_join_tx:
            return 0

        return 8 if self.fifo_join_rx else 4
