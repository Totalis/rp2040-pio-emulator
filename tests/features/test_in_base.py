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
import pytest

from pioemu import clock_cycles_reached, emulate, ShiftRegister, State

from ..opcodes import Opcodes
from ..support import emulate_single_instruction


@pytest.mark.parametrize(
    "opcode, in_base, pin_values, expected_contents",
    [
        pytest.param(0x4003, 5, 0x0000_00A0, 0xA000_0000, id="in pins, 3"),
        pytest.param(0x4004, 30, 0x4000_0001, 0x5000_0000, id="wraps after GPIO 31"),
        pytest.param(0x4000, 16, 0xDEAD_BEEF, 0xBEEF_DEAD, id="in pins, 32"),
    ],
)
def test_in_pins_starts_from_in_base(
    opcode: int, in_base: int, pin_values: int, expected_contents: int
):
    _, new_state = emulate_single_instruction(
        opcode, initial_state=State(pin_values=pin_values), in_base=in_base
    )

    assert new_state.input_shift_register.contents == expected_contents


@pytest.mark.parametrize(
    "opcode, expected_x_register",
    [
        pytest.param(0xA020, 0xBEEF_DEAD, id="mov x, pins"),
        pytest.param(0xA028, 0x4110_2152, id="mov x, ~pins"),
    ],
)
def test_mov_from_pins_starts_from_in_base(opcode: int, expected_x_register: int):
    _, new_state = emulate_single_instruction(
        opcode, initial_state=State(pin_values=0xDEAD_BEEF), in_base=16
    )

    assert new_state.x_register == expected_x_register


@pytest.mark.parametrize(
    "opcode, in_base, pin_values, expected_program_counter",
    [
        pytest.param(0x20A2, 5, 1 << 7, 1, id="wait 1 pin, 2 when high"),
        pytest.param(0x20A2, 5, 1 << 2, 0, id="wait 1 pin, 2 when low"),
        pytest.param(0x2022, 5, 1 << 2, 1, id="wait 0 pin, 2 when low"),
        pytest.param(0x2022, 5, 1 << 7, 0, id="wait 0 pin, 2 when high"),
        pytest.param(0x20A2, 31, 1 << 1, 1, id="wait 1 pin, 2 wraps after GPIO 31"),
    ],
)
def test_wait_pin_is_relative_to_in_base(
    opcode: int, in_base: int, pin_values: int, expected_program_counter: int
):
    _, new_state = emulate_single_instruction(
        opcode,
        initial_state=State(pin_values=pin_values),
        in_base=in_base,
        advance_program_counter=True,
    )

    assert new_state.program_counter == expected_program_counter


@pytest.mark.parametrize(
    "opcode",
    [
        pytest.param(0x2082, id="wait 1 gpio, 2"),
        pytest.param(0x00C1, id="jmp pin"),
    ],
)
def test_absolute_pins_ignore_in_base(opcode: int):
    _, new_state = next(
        emulate(
            [opcode, Opcodes.nop()],
            stop_when=clock_cycles_reached(1),
            initial_state=State(pin_values=1 << 2),
            jmp_pin=2,
            in_base=5,
        )
    )

    assert new_state.program_counter == 1


def test_in_base_defaults_to_first_pin():
    _, new_state = next(
        emulate(
            [0x4000],
            stop_when=clock_cycles_reached(1),
            initial_state=State(pin_values=0xDEAD_BEEF),
        )
    )

    assert new_state.input_shift_register == ShiftRegister(0xDEAD_BEEF, 32)


@pytest.mark.parametrize("in_base", [-1, 32])
def test_validation_of_invalid_in_base(in_base: int):
    with pytest.raises(ValueError):
        next(
            emulate(
                [Opcodes.nop()],
                stop_when=clock_cycles_reached(1),
                in_base=in_base,
            )
        )
