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
from typing import Dict, List

import pytest

from pioemu import (
    BlockState,
    PioBlock,
    ShiftRegister,
    State,
    StateMachineConfig,
    clock_cycles_reached,
    emulate,
)

NOP = 0xA042
SET_PINS = 0xE000
SET_PINDIRS = 0xE080
OUT_PINS_5 = 0x6005
OUT_PINDIRS_5 = 0x6085
MOV_PINS_X = 0xA001

STICKY = {"out_sticky": True}
INLINE = {"inline_out_en": True, "out_en_sel": 4}


def make_block(
    opcodes: List[int],
    settings: Dict,
    data: int = 0,
    toggled: int = SET_PINS,
    directions: int = 0x1F,
) -> PioBlock:
    """
    Creates a block in which state machine 1 runs the opcodes, while state machine 0 writes 31 and 0 to
    the same five pins in turn.
    """

    defaults = {"out_count": 5, "set_count": 5, "start": 2, "wrap_target": 2}

    return PioBlock(
        [toggled | 0x1F, toggled, *opcodes],
        [
            StateMachineConfig(wrap_top=1),
            StateMachineConfig(**(defaults | settings)),
        ],
        initial_state=BlockState(
            pin_directions=directions,
            state_machines={
                1: State(
                    program_counter=2,
                    x_register=data,
                    output_shift_register=ShiftRegister(data, 0),
                )
            },
        ),
    )


def pin_values(block: PioBlock, clock_cycles: int = 8) -> List[int]:
    return [block.step().after.output_values for _ in range(clock_cycles)]


def pin_directions(block: PioBlock, clock_cycles: int = 8) -> List[int]:
    return [block.step().after.pin_directions for _ in range(clock_cycles)]


# The expected values throughout this file were measured on the RP2040


@pytest.mark.parametrize(
    "opcodes, settings, expected_values",
    [
        pytest.param(
            [SET_PINS | 21, NOP],
            {"wrap_target": 3},
            [21, 0, 31, 0, 31, 0, 31, 0],
            id="not sticky",
        ),
        pytest.param([SET_PINS | 21, NOP], STICKY, [21] * 8, id="set pins"),
        pytest.param([MOV_PINS_X, NOP], STICKY, [21] * 8, id="mov pins"),
        pytest.param([OUT_PINS_5, NOP, 4], STICKY, [21] * 8, id="out pins"),
        pytest.param([SET_PINS | 21, 0x80A0], STICKY, [21] * 8, id="while stalled"),
        pytest.param([SET_PINS | 21, 0xC020], STICKY, [21] * 8, id="during irq wait"),
        pytest.param(
            [SET_PINS | 21 | 0x300, SET_PINS | 10 | 0x1F00],
            STICKY,
            [21] * 4 + [10] * 4,
            id="during delay cycles",
        ),
        pytest.param(
            [SET_PINS | 21, NOP],
            STICKY | {"clock_divider": 4},
            [21] * 8,
            id="between the cycles of the clock divider",
        ),
        pytest.param(
            [SET_PINS | 21, NOP, SET_PINDIRS | 31, NOP],
            STICKY | {"wrap_target": 5},
            [21, 21, 31, 0, 31, 0, 31, 0],
            id="until pin directions are written",
        ),
        pytest.param(
            [SET_PINS | 21, NOP, OUT_PINS_5, NOP],
            STICKY | {"out_count": 0, "wrap_target": 5},
            [21, 21, 31, 0, 31, 0, 31, 0],
            id="until something is written to no pins",
        ),
        pytest.param(
            [SET_PINS | 21, 0xE023],
            STICKY | {"wrap_target": 3},
            [21] * 8,
            id="other destinations do not matter",
        ),
    ],
)
def test_sticky_pin_values(opcodes, settings, expected_values):
    assert pin_values(make_block(opcodes, settings, data=21)) == expected_values


def test_sticky_pin_directions():
    opcodes = [SET_PINDIRS | 21, NOP, SET_PINS | 10, NOP]
    settings = STICKY | {"wrap_target": 5}
    block = make_block(opcodes, settings, toggled=SET_PINDIRS)

    assert pin_directions(block) == [21, 21, 31, 0, 31, 0, 31, 0]


def test_side_set_is_not_sticky():
    # set pins, 21 / nop / nop side 0 / nop, with an optional side-set
    opcodes = [SET_PINS | 21, NOP, NOP | 0x1000, NOP]
    settings = STICKY | {"side_set_count": 1, "side_set_opt": True, "wrap_target": 5}

    assert pin_values(make_block(opcodes, settings)) == [21, 21, 20] + [21] * 5


def test_side_set_takes_precedence_for_a_single_cycle():
    opcodes = [SET_PINS | 21 | 0x1300]  # set pins, 21 side 0 [3]
    settings = STICKY | {"side_set_count": 1, "side_set_opt": True, "clock_divider": 4}

    assert pin_values(make_block(opcodes, settings)) == [20] + [21] * 7


def test_remains_while_stopped():
    block = make_block([SET_PINS | 21, NOP], STICKY)
    block.step()
    block.stop(1)

    assert pin_values(block) == [21] * 8


def test_restart_ends_sticky_write():
    block = make_block([SET_PINS | 21, NOP], STICKY | {"wrap_target": 3})
    pin_values(block, 4)
    block.restart(1)

    assert pin_values(block, 4) == [31, 0, 31, 0]


def test_directly_executed_instruction_replaces_sticky_write():
    block = make_block([SET_PINS | 21, NOP], STICKY | {"wrap_target": 3})
    pin_values(block, 2)
    block.execute(1, SET_PINS | 10)

    assert pin_values(block, 4) == [10] * 4


def test_highest_numbered_state_machine_wins_while_both_are_sticky():
    opcodes = [SET_PINS | 21, SET_PINS | 1]
    block = PioBlock(
        opcodes,
        [
            StateMachineConfig(start=0, wrap_top=0, out_sticky=True),
            StateMachineConfig(start=1, wrap_target=1, set_count=2, out_sticky=True),
        ],
    )

    assert pin_values(block, 4) == [0b10101] * 4

    block = PioBlock(
        [SET_PINS | 21, SET_PINS | 2],
        [
            StateMachineConfig(start=0, wrap_top=0, out_sticky=True),
            StateMachineConfig(start=1, wrap_target=1, set_count=2, out_sticky=True),
        ],
    )

    assert pin_values(block, 4) == [0b10110] * 4


@pytest.mark.parametrize("opcode", [OUT_PINS_5, MOV_PINS_X])
@pytest.mark.parametrize(
    "settings, data, expected_values",
    [
        pytest.param(INLINE, 26, [21, 0, 26, 0, 31, 0], id="enabled"),
        pytest.param(INLINE, 5, [21, 0, 31, 0, 31, 0], id="not enabled"),
        pytest.param(INLINE | STICKY, 26, [21, 21] + [26] * 4, id="sticky, enabled"),
        pytest.param(
            INLINE | STICKY, 5, [21, 21, 31, 0, 31, 0], id="sticky, not enabled"
        ),
    ],
)
def test_inline_enable(opcode, settings, data, expected_values):
    opcodes = [SET_PINS | 21, NOP, opcode, NOP]
    block = make_block(opcodes, settings | {"wrap_target": 5}, data=data)

    assert pin_values(block, 6) == expected_values


@pytest.mark.parametrize(
    "data, expected_directions",
    [
        pytest.param(26, [21, 21, 26, 26, 26, 26], id="enabled"),
        pytest.param(5, [21, 21, 31, 0, 31, 0], id="not enabled"),
    ],
)
def test_inline_enable_of_pin_directions(data, expected_directions):
    opcodes = [SET_PINDIRS | 21, NOP, OUT_PINDIRS_5, NOP]
    settings = INLINE | STICKY | {"wrap_target": 5}
    block = make_block(opcodes, settings, data=data, toggled=SET_PINDIRS)

    assert pin_directions(block, 6) == expected_directions


def test_inline_enable_does_not_apply_to_set():
    block = make_block([SET_PINS | 5, NOP], INLINE | STICKY)

    assert pin_values(block) == [5] * 8


@pytest.mark.parametrize(
    "opcode, enable_bit, data, enabled",
    [
        pytest.param(0x600C, 8, 0x105, True, id="out pins, 12 has bit 8"),
        pytest.param(0x6008, 8, 0x105, False, id="out pins, 8 does not"),
        pytest.param(MOV_PINS_X, 31, 0x8000_0005, True, id="mov pins, x"),
        pytest.param(0xA009, 31, 0x7FFF_FFFA, True, id="mov pins, ~x"),
    ],
)
def test_inline_enable_uses_bits_without_a_pin(opcode, enable_bit, data, enabled):
    settings = STICKY | INLINE | {"out_en_sel": enable_bit, "wrap_target": 3}
    block = make_block([opcode, NOP], settings, data=data)

    assert pin_values(block, 4) == ([5] * 4 if enabled else [31, 0, 31, 0])


def test_write_that_is_not_enabled_still_shifts():
    block = make_block([OUT_PINS_5, NOP], INLINE, data=0x2F)

    state = block.step().after.state_machines[1]

    assert state.output_shift_register == ShiftRegister(1, 5)


def test_sticky_write_is_part_of_the_state():
    block = make_block([SET_PINS | 21, NOP], STICKY | {"wrap_target": 3})
    block.step()
    earlier_state = block.state
    block.restart(1)
    pin_values(block)
    block.state = earlier_state

    assert pin_values(block) == [21] * 8


@pytest.mark.parametrize("input_source", [None, lambda _: 0])
@pytest.mark.parametrize("step_delays", [False, True])
def test_emulate_ends_side_set_after_a_single_cycle(input_source, step_delays):
    # set pins, 3 side 0 [1] / nop
    *_, (_, state) = emulate(
        [SET_PINS | 3 | 0x1100, NOP],
        initial_state=State(pin_directions=3),
        input_source=input_source,
        side_set_count=1,
        side_set_opt=True,
        step_delays=step_delays,
        stop_when=clock_cycles_reached(2),
        out_sticky=True,
    )

    assert state.pin_values == 3


@pytest.mark.parametrize("data, expected_values", [(0b10, 0b10), (0b01, 0b11)])
def test_emulate_inline_enable(data: int, expected_values: int):
    _, state = next(
        emulate(
            [MOV_PINS_X],
            initial_state=State(pin_values=0b11, x_register=data),
            stop_when=clock_cycles_reached(1),
            out_count=2,
            inline_out_en=True,
            out_en_sel=1,
        )
    )

    assert state.pin_values == expected_values


@pytest.mark.parametrize(
    "settings",
    [{}, STICKY, INLINE, INLINE | STICKY],
    ids=lambda settings: str(settings),
)
@pytest.mark.parametrize("input_delay", [False, True])
def test_input_source_is_not_invoked_more_often(settings: Dict, input_delay: bool):
    def count_invocations(destination: int, **settings) -> int:
        clocks: List[int] = []

        def input_source(clock: int) -> int:
            clocks.append(clock)
            return 0xFFFF_FFFF

        for _ in emulate(
            [0xA000 | destination << 5],  # mov pins, pins or mov x, pins
            input_source=input_source,
            input_delay=input_delay,
            stop_when=clock_cycles_reached(6),
            **settings,
        ):
            pass

        return len(clocks)

    assert count_invocations(0, **settings) == count_invocations(1)


@pytest.mark.parametrize("out_en_sel", [-1, 32])
def test_validation(out_en_sel: int):
    with pytest.raises(ValueError, match="out_en_sel"):
        StateMachineConfig(out_en_sel=out_en_sel)
