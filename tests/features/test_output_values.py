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
import pytest

from pioemu import State, clock_cycles_reached, emulate
from pioemu.shift_register import ShiftRegister

from ..opcodes import Opcodes

SET_PINS_1 = 0xE001
SET_PINDIRS_0 = 0xE080
SET_PINDIRS_1 = 0xE081


def pins_low(_: State) -> int:
    return 0


def pins_high(_: State) -> int:
    return 0xFFFF_FFFF


def run(opcodes, initial_state=State(), input_source=pins_low, **keywords):
    """Executes each of the instructions once and returns the resulting states."""

    return [
        state
        for _, state in emulate(
            opcodes,
            stop_when=clock_cycles_reached(len(opcodes)),
            initial_state=initial_state,
            input_source=input_source,
            **keywords,
        )
    ]


@pytest.mark.parametrize(
    "opcode, keywords",
    [
        pytest.param(SET_PINS_1, {}, id="set pins, 1"),
        pytest.param(0x6001, {"out_count": 1}, id="out pins, 1"),
        pytest.param(0xA001, {"out_count": 1}, id="mov pins, x"),
        pytest.param(0xB042, {"side_set_count": 1}, id="nop side 1"),
    ],
)
def test_value_written_to_input_appears_when_it_becomes_an_output(opcode, keywords):
    side_set = 0x1000 if "side_set_count" in keywords else 0

    states = run(
        [opcode, Opcodes.nop() | side_set, SET_PINDIRS_1 | side_set],
        State(x_register=1, output_shift_register=ShiftRegister(1, 0)),
        **keywords,
    )

    assert [state.pin_values for state in states] == [0, 0, 1]
    assert [state.output_values for state in states] == [1, 1, 1]


def test_output_value_is_kept_while_pin_is_an_input():
    states = run(
        [SET_PINS_1, SET_PINDIRS_0, Opcodes.nop(), SET_PINDIRS_1],
        State(pin_directions=1),
    )

    assert [state.pin_values for state in states] == [1, 1, 0, 1]


def test_open_drain_signal():
    """The program only ever changes the direction of the pin, whose output value is low."""

    states = run(
        [SET_PINDIRS_1, Opcodes.nop(), SET_PINDIRS_0, Opcodes.nop(), SET_PINDIRS_1],
        input_source=pins_high,
    )

    assert [state.pin_values & 1 for state in states] == [0, 0, 0, 1, 0]


def test_written_values_are_not_read_back_from_inputs():
    # set pins, 1 and in pins, 1
    *_, state = run([SET_PINS_1, 0x4001], shift_isr_right=False)

    assert state.input_shift_register == ShiftRegister(0, 1)


def test_output_values_are_kept_when_resuming():
    *_, state = run([SET_PINS_1, Opcodes.nop()])

    _, state = next(
        emulate(
            [Opcodes.nop(), Opcodes.nop(), SET_PINDIRS_1],
            stop_when=lambda *_: False,
            initial_state=State(
                program_counter=2,
                pin_values=state.pin_values,
                output_values=state.output_values,
            ),
            input_source=pins_low,
        )
    )

    assert state.pin_values == 1


def test_values_are_not_kept_apart_without_input_source():
    states = run([SET_PINS_1, SET_PINDIRS_1], input_source=None)

    assert [state.pin_values for state in states] == [1, 1]
    assert [state.output_values for state in states] == [None, None]
