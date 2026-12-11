# Copyright 2025 Nathan Young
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
from collections import deque

import pytest

from pioemu import State, clock_cycles_reached, emulate
from pioemu.shift_register import ShiftRegister

from ..opcodes import Opcodes
from ..support import instruction_param


# fmt: off
@pytest.mark.parametrize(
    "opcode, initial_state, expected_state",
    [
        # Test PIO stalls when auto-pull threshold reached with empty FIFO
        instruction_param(
            "out pins, 32",
            0x6000,
            State(pin_values=0xFFFF_FFFF, transmit_fifo=deque(), output_shift_register=ShiftRegister(0, 32)),
            State(pin_values=0xFFFF_FFFF, transmit_fifo=deque(), output_shift_register=ShiftRegister(0, 32)),
            expected_program_counter=0,  # Should stall when threshold reached
        ),

        # Test PIO stalls when auto-pull threshold reached with non-empty FIFO
        instruction_param(
            "out pins, 32",
            0x6000,
            State(pin_values=0xFFFF_FFFF, transmit_fifo=deque([0xAAAA_AAAA]), output_shift_register=ShiftRegister(0, 32)),
            State(pin_values=0xFFFF_FFFF, transmit_fifo=deque(), output_shift_register=ShiftRegister(0xAAAA_AAAA, 0)),
            expected_program_counter=0,  # Should stall when threshold reached
        ),

        # Test OSR refills after last bits shifted out when FIFO is not empty
        instruction_param(
            "out pins, 8",
            0x6008,
            State(pin_values=0xFFFF_FFFF, transmit_fifo=deque([0xAAAA_AAAA]), output_shift_register=ShiftRegister(0xFF, 24)),
            State(pin_values=0x0000_00FF, transmit_fifo=deque(), output_shift_register=ShiftRegister(0xAAAA_AAAA, 0)),
        ),

        # Test OSR refills during instructions other than OUT when FIFO is not empty
        instruction_param(
            "nop",
            0xA042,
            State(transmit_fifo=deque([0xAAAA_AAAA]), output_shift_register=ShiftRegister(0, 32)),
            State(transmit_fifo=deque(), output_shift_register=ShiftRegister(0xAAAA_AAAA, 0)),
        ),

        instruction_param(
            "jmp x--, 1",
            0x0041,
            State(x_register=2, transmit_fifo=deque([0xAAAA_AAAA]), output_shift_register=ShiftRegister(0, 32)),
            State(x_register=1, transmit_fifo=deque(), output_shift_register=ShiftRegister(0xAAAA_AAAA, 0)),
        ),

        instruction_param(
            "wait 1 gpio 0 (stalled)",
            0x2080,
            State(transmit_fifo=deque([0xAAAA_AAAA]), output_shift_register=ShiftRegister(0, 32)),
            State(transmit_fifo=deque(), output_shift_register=ShiftRegister(0xAAAA_AAAA, 0)),
            expected_program_counter=0,
        ),

        # Test OSR does not refill before auto-pull threshold reached
        instruction_param(
            "nop (below threshold)",
            0xA042,
            State(transmit_fifo=deque([0xAAAA_AAAA]), output_shift_register=ShiftRegister(5, 31)),
            State(transmit_fifo=deque([0xAAAA_AAAA]), output_shift_register=ShiftRegister(5, 31)),
        ),

        # Test OSR does not refill after it has been written to
        instruction_param(
            "mov osr, x",
            0xA0E1,
            State(x_register=7, transmit_fifo=deque([0xAAAA_AAAA]), output_shift_register=ShiftRegister(0, 32)),
            State(x_register=7, transmit_fifo=deque([0xAAAA_AAAA]), output_shift_register=ShiftRegister(7, 0)),
        ),

        # Test PULL does nothing when OSR is full
        instruction_param(
            "pull block (OSR full and FIFO not empty)",
            0x80A0,
            State(transmit_fifo=deque([0xAAAA_AAAA]), output_shift_register=ShiftRegister(5, 0)),
            State(transmit_fifo=deque([0xAAAA_AAAA]), output_shift_register=ShiftRegister(5, 0)),
        ),

        instruction_param(
            "pull block (OSR full and FIFO empty)",
            0x80A0,
            State(transmit_fifo=deque(), output_shift_register=ShiftRegister(5, 0)),
            State(transmit_fifo=deque(), output_shift_register=ShiftRegister(5, 0)),
        ),

        instruction_param(
            "pull noblock (OSR full and FIFO empty)",
            0x8080,
            State(x_register=7, transmit_fifo=deque(), output_shift_register=ShiftRegister(5, 0)),
            State(x_register=7, transmit_fifo=deque(), output_shift_register=ShiftRegister(5, 0)),
        ),

        # Test PULL takes a single value when OSR is empty
        instruction_param(
            "pull block (OSR empty and FIFO not empty)",
            0x80A0,
            State(transmit_fifo=deque([1, 2]), output_shift_register=ShiftRegister(0, 32)),
            State(transmit_fifo=deque([2]), output_shift_register=ShiftRegister(1, 0)),
        ),

        instruction_param(
            "pull block (OSR empty and FIFO empty)",
            0x80A0,
            State(transmit_fifo=deque(), output_shift_register=ShiftRegister(0, 32)),
            State(transmit_fifo=deque(), output_shift_register=ShiftRegister(0, 32)),
            expected_program_counter=0,
        ),
    ]
)
# fmt: on
def test_auto_pull(opcode: int, initial_state: State, expected_state: State):
    _, new_state = next(
        emulate(
            [opcode, Opcodes.nop()],
            initial_state=initial_state,
            stop_when=clock_cycles_reached(1),
            auto_pull=True,
        )
    )

    assert new_state == expected_state
