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
from collections import deque

import pytest

from pioemu import ShiftRegister, State
from pioemu.state_machine import StateMachine
from pioemu.state_machine_config import StateMachineConfig
from pioemu.writes import NO_WRITES, Writes

CONFIG = StateMachineConfig(
    out_base=30, out_count=4, set_base=8, set_count=3, auto_pull=True
)


def writes_of(
    opcodes, config: StateMachineConfig, steps: int = 1, number: int = 0, **state
):
    """Returns what was written during each step."""

    state.setdefault("output_shift_register", ShiftRegister(0b0110, 0))
    machine = StateMachine(
        opcodes,
        config,
        number=number,
        initial_state=State(**state),
        step_delays=True,
    )
    writes = []

    for _ in range(steps):
        machine.begin_step()
        assert machine.complete_step()
        writes.append(machine.writes)

    return writes


# fmt: off
@pytest.mark.parametrize(
    "opcode, expected",
    [
        pytest.param(0xA042, NO_WRITES, id="nop"),
        pytest.param(0xE022, NO_WRITES, id="set x, 2"),
        pytest.param(0xE002, Writes(pin_values_mask=0x700, pin_values=0x200), id="set pins, 2"),
        pytest.param(0xE000, Writes(pin_values_mask=0x700), id="set pins, 0"),
        pytest.param(0xE085, Writes(pin_directions_mask=0x700, pin_directions=0x500), id="set pindirs, 5"),
        pytest.param(0x6004, Writes(pin_values_mask=0xC000_0003, pin_values=0x8000_0001), id="out pins, 4 wraps after GPIO 31"),
        pytest.param(0x6002, Writes(pin_values_mask=0xC000_0003, pin_values=0x8000_0000), id="out pins, 2 writes all of the pins"),
        pytest.param(0x6084, Writes(pin_directions_mask=0xC000_0003, pin_directions=0x8000_0001), id="out pindirs, 4"),
        pytest.param(0x6024, NO_WRITES, id="out x, 4"),
        pytest.param(0xA007, Writes(pin_values_mask=0xC000_0003, pin_values=0x8000_0001), id="mov pins, osr"),
        pytest.param(0xA027, NO_WRITES, id="mov x, osr"),
        pytest.param(0xC003, Writes(irq_flags_set=0b1000), id="irq set 3"),
        pytest.param(0xC013, Writes(irq_flags_set=0b0001), id="irq set 3 rel"),
        pytest.param(0xC023, Writes(irq_flags_set=0b1000), id="irq wait 3"),
        pytest.param(0xC043, Writes(irq_flags_cleared=0b1000), id="irq clear 3"),
        pytest.param(0x20C2, Writes(irq_flags_cleared=0b0100), id="wait 1 irq 2"),
        pytest.param(0x2042, NO_WRITES, id="wait 0 irq 2 stalled"),
        pytest.param(0x20C1, NO_WRITES, id="wait 1 irq 1 stalled"),
    ],
)
# fmt: on
def test_writes_of_instruction(opcode: int, expected: Writes):
    assert writes_of([opcode], CONFIG, number=1, irq_flags=0b0100) == [expected]


def test_written_value_does_not_depend_on_pin_directions():
    config = StateMachineConfig(set_base=8, set_count=3)

    assert writes_of([0xE002], config, output_values=0, pin_directions=0) == [
        Writes(pin_values_mask=0x700, pin_values=0x200)
    ]


def test_out_does_not_write_when_stalled():
    writes = writes_of(
        [0x6004],  # out pins, 4
        CONFIG,
        output_shift_register=ShiftRegister(0, 32),
        transmit_fifo=deque([0b0001]),
        steps=2,
    )

    assert writes == [
        NO_WRITES,
        Writes(pin_values_mask=0xC000_0003, pin_values=0x4000_0000),
    ]


def test_side_set_takes_precedence_over_instruction():
    config = StateMachineConfig(
        set_base=8, set_count=3, side_set_base=10, side_set_count=2
    )

    assert writes_of([0xF007], config) == [  # set pins, 7 side 2
        Writes(pin_values_mask=0xF00, pin_values=0xB00)
    ]


def test_side_set_of_pin_directions():
    config = StateMachineConfig(
        set_base=8, side_set_base=10, side_set_count=1, side_set_pindirs=True
    )

    assert writes_of([0xF042], config) == [  # set y, 2 side 1
        Writes(pin_directions_mask=0x400, pin_directions=0x400)
    ]


def test_side_set_that_is_not_enabled():
    config = StateMachineConfig(side_set_count=1, side_set_opt=True)

    assert writes_of([0xA042, 0xB042], config, steps=2) == [
        NO_WRITES,
        Writes(pin_values_mask=0b1),
    ]


def test_side_set_is_repeated_while_stalled():
    config = StateMachineConfig(side_set_count=1)

    assert (
        writes_of([0x90A0], config, steps=3)  # pull block side 1
        == [Writes(pin_values_mask=0b1, pin_values=0b1)] * 3
    )


def test_nothing_is_written_during_delay_cycles():
    config = StateMachineConfig(side_set_count=1)

    assert writes_of([0xF201], config, steps=3) == [  # set pins, 1 side 1 [2]
        Writes(pin_values_mask=0b11111, pin_values=0b1),
        NO_WRITES,
        NO_WRITES,
    ]


def test_irq_wait_only_writes_once():
    config = StateMachineConfig(side_set_count=1)

    assert writes_of([0xD022], config, steps=3) == [  # irq wait 2 side 1
        Writes(pin_values_mask=0b1, pin_values=0b1, irq_flags_set=0b100),
        NO_WRITES,
        NO_WRITES,
    ]
