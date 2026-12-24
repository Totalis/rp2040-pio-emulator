# Copyright 2021, 2025 Nathan Young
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


def test_side_set_is_not_mistaken_for_delay():
    opcode = 0xF001  # set pins, 1 side 1

    _, new_state = next(
        emulate(
            [opcode],
            stop_when=clock_cycles_reached(1),
            side_set_base=1,
            side_set_count=1,
        )
    )

    assert new_state.clock == 1


@pytest.mark.parametrize(
    "opcode, pin_base, pin_count, initial_pin_values, expected_pin_values",
    [
        pytest.param(0xE001, 1, 1, 0, 1, id="set pins, 1 side 0"),
        pytest.param(0xF001, 1, 1, 0, 3, id="set pins, 1 side 1"),
        pytest.param(0x0000, 1, 1, 3, 1, id="jmp 0 side 0"),
        pytest.param(0x1000, 1, 1, 1, 3, id="jmp 0 side 1"),
        pytest.param(0xBC42, 5, 3, 0, 0xE0, id="nop side 7"),
        pytest.param(0xA042, 24, 5, 0xFFFF_FFFF, 0xE0FF_FFFF, id="nop side 0"),
        pytest.param(0xBC42, 30, 3, 0, 0xC000_0001, id="wraps after GPIO 31"),
    ],
)
def test_side_set_changes_pin_values(
    opcode: int,
    pin_base: int,
    pin_count: int,
    initial_pin_values: int,
    expected_pin_values: int,
):
    _, new_state = next(
        emulate(
            [opcode],
            initial_state=State(pin_values=initial_pin_values),
            stop_when=clock_cycles_reached(1),
            side_set_base=pin_base,
            side_set_count=pin_count,
        )
    )

    assert new_state.pin_values == expected_pin_values


@pytest.mark.parametrize(
    "opcode, pin_base, pin_count, expected_pin_values, expected_clock",
    [
        pytest.param(0x0000, 1, 1, 0b0110, 1, id="jmp 0"),
        pytest.param(0x0800, 1, 1, 0b0110, 1, id="jmp 0 with unused side-set bit"),
        pytest.param(0x0700, 1, 1, 0b0110, 8, id="jmp 0 [7]"),
        pytest.param(0x1000, 1, 1, 0b0100, 1, id="jmp 0 side 0"),
        pytest.param(0x1800, 1, 1, 0b0110, 1, id="jmp 0 side 1"),
        pytest.param(0x1700, 1, 1, 0b0100, 8, id="jmp 0 side 0 [7]"),
        pytest.param(0xB942, 0, 2, 0b0110, 2, id="nop side 2 [1]"),
        pytest.param(0xBF42, 0, 4, 0b1111, 1, id="nop side 15"),
        pytest.param(0xAF42, 0, 4, 0b0110, 1, id="nop with unused side-set bits"),
        pytest.param(0xBF42, 0, 0, 0b0110, 16, id="nop side 0 [15] without pins"),
    ],
)
def test_optional_side_set(
    opcode: int,
    pin_base: int,
    pin_count: int,
    expected_pin_values: int,
    expected_clock: int,
):
    _, new_state = next(
        emulate(
            [opcode],
            initial_state=State(pin_values=0b0110),
            stop_when=clock_cycles_reached(1),
            side_set_base=pin_base,
            side_set_count=pin_count,
            side_set_opt=True,
        )
    )

    assert new_state.pin_values == expected_pin_values
    assert new_state.clock == expected_clock


@pytest.mark.parametrize(
    "opcode, side_set_opt, expected_pin_directions",
    [
        pytest.param(0xA042, False, 0b1001, id="nop side 0"),
        pytest.param(0xA842, False, 0b1011, id="nop side 1"),
        pytest.param(0xB842, False, 0b1111, id="nop side 3"),
        pytest.param(0xAC42, True, 0b1101, id="nop when optional"),
        pytest.param(0xB442, True, 0b1011, id="nop side 1 when optional"),
        pytest.param(0xE886, False, 0b0010, id="set pindirs, 6 side 1"),
        pytest.param(0xF081, False, 0b0101, id="set pindirs, 1 side 2"),
    ],
)
def test_side_set_changes_pin_directions(
    opcode: int, side_set_opt: bool, expected_pin_directions: int
):
    _, new_state = next(
        emulate(
            [opcode],
            initial_state=State(pin_directions=0b1101, pin_values=0b1010),
            stop_when=clock_cycles_reached(1),
            side_set_base=1,
            side_set_count=2,
            side_set_opt=side_set_opt,
            side_set_pindirs=True,
        )
    )

    assert new_state.pin_directions == expected_pin_directions
    assert new_state.pin_values == 0b1010


def test_set_pins_and_side_set_of_pin_directions_within_same_instruction():
    opcode = 0xF001  # set pins, 1 side 1

    _, new_state = next(
        emulate(
            [opcode],
            stop_when=clock_cycles_reached(1),
            side_set_count=1,
            side_set_pindirs=True,
        )
    )

    assert new_state.pin_values == 1
    assert new_state.pin_directions == 1


@pytest.mark.parametrize(
    "opcode, side_set_pindirs, expected_pin_values, expected_pin_directions",
    [
        pytest.param(0x98A0, False, 1, 0, id="pull block side 1"),
        pytest.param(0x98A0, True, 0, 1, id="pull block side 1 with pindirs"),
        pytest.param(0x88A0, False, 0, 0, id="pull block"),
    ],
)
def test_optional_side_set_takes_place_when_stalled(
    opcode: int,
    side_set_pindirs: bool,
    expected_pin_values: int,
    expected_pin_directions: int,
):
    _, new_state = next(
        emulate(
            [opcode],
            stop_when=clock_cycles_reached(1),
            side_set_count=1,
            side_set_opt=True,
            side_set_pindirs=side_set_pindirs,
        )
    )

    assert new_state.program_counter == 0
    assert new_state.pin_values == expected_pin_values
    assert new_state.pin_directions == expected_pin_directions


@pytest.mark.parametrize(
    "side_set_count, side_set_opt", [(-1, False), (6, False), (-1, True), (5, True)]
)
def test_invalid_side_set_count(side_set_count: int, side_set_opt: bool):
    with pytest.raises(ValueError, match="side_set_count"):
        next(
            emulate(
                [0xA042],
                stop_when=clock_cycles_reached(1),
                side_set_count=side_set_count,
                side_set_opt=side_set_opt,
            )
        )
