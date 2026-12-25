# Copyright 2021, 2022, 2023 Nathan Young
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
import pytest

from pioemu import State, emulate


def test_programs_wrap_by_default():
    x_register_series = [
        state.x_register
        for _, state in emulate(
            [0xA029],  # invert all bits in the X register on each invocation
            stop_when=lambda _, state: state.clock == 3,
            initial_state=State(x_register=0),
        )
    ]

    assert x_register_series == [0xFFFF_FFFF, 0x0000_0000, 0xFFFF_FFFF]


def test_wrapping():
    opcodes = [0xE020 + i for i in range(4)]

    x_register_series = [
        state.x_register
        for _, state in emulate(
            opcodes,
            wrap_target=1,
            wrap_top=2,
            stop_when=lambda _, state: state.clock == 4,
        )
    ]

    assert x_register_series == [0, 1, 2, 1]


def test_programs_wrap_after_last_instruction_by_default():
    opcodes = [0xE020 + i for i in range(3)]

    x_register_series = [
        state.x_register
        for _, state in emulate(
            opcodes,
            stop_when=lambda _, state: state.clock == 4,
        )
    ]

    assert x_register_series == [0, 1, 2, 0]


def test_wrapping_after_first_instruction():
    opcodes = [0xE020 + i for i in range(3)]

    program_counter_series = [
        state.program_counter
        for _, state in emulate(
            opcodes,
            wrap_target=0,
            wrap_top=0,
            stop_when=lambda _, state: state.clock == 3,
        )
    ]

    assert program_counter_series == [0, 0, 0]


def test_program_continues_from_first_address_after_the_last():
    program_counter_series = [
        state.program_counter
        for _, state in emulate(
            [0xA042] * 32,  # nop
            initial_state=State(program_counter=30),
            wrap_target=3,
            wrap_top=5,
            stop_when=lambda _, state: state.clock == 9,
        )
    ]

    assert program_counter_series == [31, 0, 1, 2, 3, 4, 5, 3, 4]


@pytest.mark.parametrize(
    "opcode",
    [
        pytest.param(0x0025, id="jmp !x, 5 when condition not met"),
        pytest.param(0x2020, id="wait 0 pin, 0"),
        pytest.param(0xE021, id="set x, 1"),
    ],
)
def test_last_address_is_followed_by_the_first(opcode: int):
    _, new_state = next(
        emulate(
            [0xA042] * 31 + [opcode],
            initial_state=State(program_counter=31, x_register=1),
            wrap_top=5,
            stop_when=lambda _, state: state.clock == 1,
        )
    )

    assert new_state.program_counter == 0


def test_wrapping_takes_precedence_at_last_address():
    _, new_state = next(
        emulate(
            [0xA042] * 32,  # nop
            initial_state=State(program_counter=31),
            wrap_target=7,
            wrap_top=31,
            stop_when=lambda _, state: state.clock == 1,
        )
    )

    assert new_state.program_counter == 7
