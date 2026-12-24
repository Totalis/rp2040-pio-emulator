# Copyright 2023, 2024 Nathan Young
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
from itertools import islice
from typing import List

import pytest

from pioemu import clock_cycles_reached, emulate, ShiftRegister, State

from ..opcodes import Opcodes

OUT_EXEC = 0x60F0  # out exec, 16
MOV_EXEC = 0xA081  # mov exec, x


def run(opcodes: List[int], steps: int, initial_state: State, **kwargs) -> List[State]:
    generator = emulate(
        opcodes, stop_when=lambda *_: False, initial_state=initial_state, **kwargs
    )

    return [state for _, state in islice(generator, steps)]


def osr_with(opcode: int, **kwargs) -> State:
    return State(output_shift_register=ShiftRegister(opcode, 0), **kwargs)


@pytest.mark.parametrize(
    "opcode, initial_state",
    [
        pytest.param(OUT_EXEC, osr_with(0xE025), id="out exec, 16"),
        pytest.param(0x60E0, osr_with(0xFFFF_E025), id="out exec, 32"),
        pytest.param(MOV_EXEC, State(x_register=0xFFFF_E025), id="mov exec, x"),
        pytest.param(0xA089, State(x_register=0xFFFF_1FDA), id="mov exec, ~x"),
    ],
)
def test_instruction_is_executed_on_next_clock_cycle(opcode: int, initial_state: State):
    first, second = run([opcode, Opcodes.nop()], 2, initial_state)

    assert (first.clock, first.program_counter) == (1, 1)
    assert first.x_register == initial_state.x_register
    assert first.exec_opcode == 0xE025  # set x, 5

    assert (second.clock, second.program_counter) == (2, 1)
    assert second.x_register == 5
    assert second.exec_opcode is None


def test_both_instructions_are_delayed():
    # out exec, 16 [7] with set x, 5 [2]
    first, second = run([0x67F0, Opcodes.nop()], 2, osr_with(0xE225))

    assert first.clock == 8
    assert first.x_register == 0
    assert second.clock == 11
    assert second.x_register == 5


def test_side_set_applies_to_both_instructions():
    # out exec, 16 side 1 with nop side 2
    first, second = run([0x68F0, Opcodes.nop()], 2, osr_with(0xB042), side_set_count=2)

    assert first.pin_values == 1
    assert second.pin_values == 2


def test_supplied_instruction_stalls_until_it_completes():
    def input_source(clock: int) -> int:
        return 1 if clock >= 3 else 0

    # wait 1 gpio, 0 [1]
    states = run([OUT_EXEC, 0xE021], 5, osr_with(0x2180), input_source=input_source)

    assert [state.program_counter for state in states] == [1, 1, 1, 1, 0]
    assert [state.clock for state in states] == [1, 2, 3, 5, 6]
    assert [state.exec_opcode for state in states] == [0x2180] * 3 + [None] * 2
    assert [state.x_register for state in states] == [0, 0, 0, 0, 1]


@pytest.mark.parametrize(
    "supplied_opcode, expected_program_counter",
    [
        pytest.param(0x0003, 3, id="jmp 3"),
        pytest.param(0x0043, 1, id="jmp x-- 3 when x is zero"),
        pytest.param(0xA0A2, 2, id="mov pc, y"),
    ],
)
def test_supplied_instruction_may_change_program_counter(
    supplied_opcode: int, expected_program_counter: int
):
    program = [OUT_EXEC] + [Opcodes.nop()] * 3

    states = run(program, 2, osr_with(supplied_opcode, y_register=2))

    assert states[-1].program_counter == expected_program_counter


def test_supplied_instruction_does_not_wrap_program():
    program = [Opcodes.nop(), OUT_EXEC, Opcodes.nop()]

    states = run(
        program,
        2,
        osr_with(0xE025, program_counter=1),
        wrap_target=0,
        wrap_top=1,
    )

    assert [state.program_counter for state in states] == [0, 0]


def test_supplied_instruction_may_supply_another():
    # The OSR supplies mov exec, x which in turn supplies set y, 9
    states = run([OUT_EXEC, Opcodes.nop()], 3, osr_with(MOV_EXEC, x_register=0xE049))

    assert [state.exec_opcode for state in states] == [MOV_EXEC, 0xE049, None]
    assert [state.program_counter for state in states] == [1, 1, 1]
    assert states[-1].y_register == 9


def test_stop_when_receives_supplied_opcode():
    received_opcodes = []

    def stop_when(opcode: int, state: State) -> bool:
        received_opcodes.append(opcode)
        return clock_cycles_reached(2)(opcode, state)

    list(
        emulate(
            [OUT_EXEC, Opcodes.nop()],
            stop_when=stop_when,
            initial_state=osr_with(0xE025),
        )
    )

    assert received_opcodes == [OUT_EXEC, 0xE025, Opcodes.nop()]


def test_emulation_can_resume_before_supplied_instruction():
    states = run([Opcodes.nop()], 1, State(exec_opcode=0xE025))

    assert states == [State(clock=1, x_register=5)]


def test_example_from_datasheet():
    """Instructions and data are both taken from the FIFO, see section 3.5.7."""

    program = [0x0000, 0x60E0, 0x0001]  # hang: jmp hang, execute: out exec, 32 ...
    transmit_fifo = deque([0x6020, 12345678, 0x4020, 0x8020])  # out x, in x, push

    states = run(
        program,
        20,
        State(program_counter=1, transmit_fifo=transmit_fifo),
        auto_pull=True,
    )

    assert states[-1].receive_fifo == deque([12345678])
