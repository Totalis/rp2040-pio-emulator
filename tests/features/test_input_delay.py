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

from pioemu import State, emulate

from ..opcodes import Opcodes

IN_PINS = 0x4001  # in pins, 1
MOV_X_PINS = 0xA020  # mov x, pins
SET_PINS_1 = 0xE001  # set pins, 1
SET_PIN_DIRECTIONS_0 = 0xE080  # set pindirs, 0


def clock_cycle_when(opcodes, predicate, **kwargs):
    """Returns the clock cycle of the instruction that causes the predicate to be satisfied."""

    for before, after in emulate(
        opcodes, stop_when=lambda _, state: state.clock > 30, **kwargs
    ):
        if predicate(after):
            return before.clock

    return None


@pytest.mark.parametrize(
    "keywords, expected_delay",
    [
        pytest.param({}, 0, id="off by default"),
        pytest.param({"input_sync_bypass": 1}, 0, id="bypass has no effect alone"),
        pytest.param({"input_delay": True}, 3, id="synchronized"),
        pytest.param({"input_delay": True, "input_sync_bypass": 1}, 1, id="bypassed"),
        pytest.param({"input_delay": True, "input_sync_bypass": 2}, 3, id="other pin"),
    ],
)
@pytest.mark.parametrize(
    "opcodes, predicate, uses_mapping",
    [
        pytest.param(
            [IN_PINS],
            lambda state: state.input_shift_register.contents != 0,
            True,
            id="in pins, 1",
        ),
        pytest.param(
            [MOV_X_PINS],
            lambda state: state.x_register != 0,
            True,
            id="mov x, pins",
        ),
        pytest.param(
            [0x20A0, Opcodes.nop()],
            lambda state: state.program_counter == 1,
            True,
            id="wait 1 pin, 0",
        ),
        pytest.param(
            [0x2080, Opcodes.nop()],
            lambda state: state.program_counter == 1,
            False,
            id="wait 1 gpio, 0",
        ),
        pytest.param(
            [0x00C2, 0x0000, Opcodes.nop()],  # Samples the pin on even clock cycles
            lambda state: state.program_counter == 2,
            False,
            id="jmp pin, 2",
        ),
    ],
)
def test_incoming_signals_are_seen_late(
    opcodes, predicate, uses_mapping, keywords, expected_delay
):
    def goes_high_at_clock_cycle_10(clock: int) -> int:
        return int(clock >= 10)

    clock = clock_cycle_when(
        opcodes, predicate, input_source=goes_high_at_clock_cycle_10, **keywords
    )

    if "input_delay" in keywords and not uses_mapping:
        expected_delay -= 1

    assert clock == 10 + expected_delay


@pytest.mark.parametrize(
    "keywords, expected_delay",
    [
        pytest.param({}, 1, id="off by default"),
        pytest.param({"input_delay": True}, 4, id="synchronized"),
        pytest.param({"input_delay": True, "input_sync_bypass": 1}, 2, id="bypassed"),
    ],
)
@pytest.mark.parametrize("delay_cycles", [0, 1, 2, 3, 6])
def test_own_outputs_are_seen_late(delay_cycles, keywords, expected_delay):
    set_pins = SET_PINS_1 | (delay_cycles << 8)

    clock = clock_cycle_when(
        [set_pins] + [MOV_X_PINS] * 8,
        lambda state: state.x_register == 1,
        initial_state=State(pin_directions=1),
        **keywords,
    )

    assert clock == max(expected_delay, delay_cycles + 1)


@pytest.mark.parametrize(
    "keywords, expected_delay",
    [
        pytest.param({"input_delay": True}, 3, id="synchronized"),
        pytest.param({"input_delay": True, "input_sync_bypass": 1}, 1, id="bypassed"),
    ],
)
def test_wait_gpio_sees_own_outputs_sooner(keywords, expected_delay):
    clock = clock_cycle_when(
        [SET_PINS_1, 0x2080, Opcodes.nop()],  # wait 1 gpio, 0
        lambda state: state.program_counter == 2,
        initial_state=State(pin_directions=1),
        **keywords,
    )

    assert clock == expected_delay


def test_pin_values_are_not_delayed():
    _, state = next(
        emulate(
            [Opcodes.nop()],
            stop_when=lambda _, state: False,
            input_source=lambda clock: 0xFFFF_FFFF if clock >= 5 else 0,
            initial_state=State(clock=5),
            input_delay=True,
        )
    )

    assert state.pin_values == 0xFFFF_FFFF


def test_short_pulses_are_seen_later_rather_than_missed():
    def pulse(clock: int) -> int:
        return int(clock == 4)

    samples = [
        after.x_register
        for _, after in emulate(
            [MOV_X_PINS],
            stop_when=lambda _, state: state.clock == 10,
            input_source=pulse,
            input_delay=True,
        )
    ]

    assert samples == [0, 0, 0, 0, 0, 0, 0, 1, 0, 0]


def test_changes_of_pin_direction_are_seen_late():
    # The output is low whereas the incoming signal is high
    opcodes = [SET_PIN_DIRECTIONS_0] + [MOV_X_PINS] * 8

    clock = clock_cycle_when(
        opcodes,
        lambda state: state.x_register == 1,
        initial_state=State(pin_directions=1),
        input_source=lambda clock: 1,
        input_delay=True,
    )

    assert clock == 4


def test_input_source_receives_earlier_states():
    received = []

    def input_source(state: State) -> int:
        received.append((state.clock, state.x_register))
        return 0

    for _ in emulate(
        [0xE021, 0xE022, 0xE023, 0xE024, MOV_X_PINS],  # set x, 1 ... set x, 4
        stop_when=lambda _, state: state.clock == 5,
        input_source=input_source,
        input_delay=True,
    ):
        pass

    assert received[-1] == (1, 1)  # Read by the instruction at clock cycle 4


def test_pins_are_taken_to_have_been_in_initial_state_beforehand():
    _, state = next(
        emulate(
            [MOV_X_PINS],
            stop_when=lambda _, state: False,
            initial_state=State(pin_values=0x0F, pin_directions=0x03),
            input_delay=True,
        )
    )

    assert state.x_register == 0x0F


@pytest.mark.parametrize("input_sync_bypass", [-1, 0x1_0000_0000])
def test_validation_of_input_sync_bypass(input_sync_bypass):
    with pytest.raises(ValueError):
        next(
            emulate(
                [Opcodes.nop()],
                stop_when=lambda _, state: False,
                input_sync_bypass=input_sync_bypass,
            )
        )
