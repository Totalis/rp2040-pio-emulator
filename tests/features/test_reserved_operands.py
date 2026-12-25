# Copyright 2026 Nathan Young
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
"""
The datasheet calls some sources and destinations reserved and assemblers have no syntax for them. The
expected results were measured on an RP2040.
"""

from collections import deque
from dataclasses import replace

import pytest

from pioemu import ShiftRegister, State, clock_cycles_reached, emulate

INITIAL_STATE = State(
    x_register=108,
    y_register=109,
    pin_values=0x0000_00F0,
    transmit_fifo=deque([1, 2]),
    receive_fifo=deque([3]),
    input_shift_register=ShiftRegister(0x1234_5678, 0),
    output_shift_register=ShiftRegister(0x8765_4321, 0),
)


@pytest.mark.parametrize(
    "opcode, expected_changes",
    [
        pytest.param(
            0x4090,
            {"input_shift_register": ShiftRegister(0xFFFF_1234, 16)},
            id="in (reserved source 4), 16",
        ),
        pytest.param(
            0x40B0,
            {"input_shift_register": ShiftRegister(0xFFFF_1234, 16)},
            id="in (reserved source 5), 16",
        ),
        pytest.param(0xA024, {"x_register": 0xFFFF_FFFF}, id="mov x, (reserved)"),
        pytest.param(0xA02C, {"x_register": 0}, id="mov x, !(reserved)"),
        pytest.param(
            0xA0E4,
            {"output_shift_register": ShiftRegister(0xFFFF_FFFF, 0)},
            id="mov osr, (reserved)",
        ),
    ],
)
def test_reserved_sources_supply_status_when_level_is_below(
    opcode: int, expected_changes: dict
):
    _, new_state = next(
        emulate(
            [opcode, 0xA042],
            initial_state=INITIAL_STATE,
            stop_when=clock_cycles_reached(1),
            status_n=3,
        )
    )

    assert new_state == replace(
        INITIAL_STATE, clock=1, program_counter=1, **expected_changes
    )


@pytest.mark.parametrize(
    "opcode", [pytest.param(0x4090, id="in"), pytest.param(0x40B0, id="in (5)")]
)
@pytest.mark.parametrize(
    "status_sel, status_n, expected_contents",
    [
        pytest.param(0, 2, 0x0000_1234, id="TX level 2 < 2"),
        pytest.param(1, 1, 0x0000_1234, id="RX level 1 < 1"),
        pytest.param(1, 2, 0xFFFF_1234, id="RX level 1 < 2"),
    ],
)
def test_reserved_sources_of_in_follow_status(
    opcode: int, status_sel: int, status_n: int, expected_contents: int
):
    _, new_state = next(
        emulate(
            [opcode, 0xA042],
            initial_state=INITIAL_STATE,
            stop_when=clock_cycles_reached(1),
            status_sel=status_sel,
            status_n=status_n,
        )
    )

    assert new_state.input_shift_register == ShiftRegister(expected_contents, 16)


@pytest.mark.parametrize(
    "opcode",
    [
        pytest.param(0xA061, id="mov (reserved), x"),
        pytest.param(0xE07F, id="set (reserved 3), 31"),
        pytest.param(0xE0BF, id="set (reserved 5), 31"),
        pytest.param(0xE0DF, id="set (reserved 6), 31"),
        pytest.param(0xE0FF, id="set (reserved 7), 31"),
    ],
)
def test_reserved_destinations_discard_data(opcode: int):
    _, new_state = next(
        emulate(
            [opcode, 0xA042],
            initial_state=INITIAL_STATE,
            stop_when=clock_cycles_reached(1),
            set_count=5,
        )
    )

    assert new_state == replace(INITIAL_STATE, clock=1, program_counter=1)
