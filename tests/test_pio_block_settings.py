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
from typing import List

import pytest

from pioemu import (
    Activity,
    BlockState,
    EmulationError,
    PioBlock,
    ShiftRegister,
    State,
    StateMachineConfig,
)

NOP = 0xA042
SET_PINS = 0xE000
COUNT = [SET_PINS | 1, SET_PINS | 2, SET_PINS | 3, SET_PINS | 4]


def outputs(block: PioBlock, clock_cycles: int) -> List[int]:
    return [block.step().after.output_values for _ in range(clock_cycles)]


# The timing of these changes was measured on the RP2040


@pytest.mark.parametrize(
    "steps, expected_values",
    [
        pytest.param(1, [2, 9, 4, 1, 2, 9], id="before it is reached"),
        pytest.param(2, [9, 4, 1, 2, 9], id="when it is next"),
        pytest.param(3, [4, 1, 2, 9], id="after it was executed"),
    ],
)
def test_set_opcodes(steps: int, expected_values: List[int]):
    block = PioBlock(COUNT, [StateMachineConfig()])
    outputs(block, steps)
    block.set_opcodes(2, SET_PINS | 9)

    assert outputs(block, len(expected_values)) == expected_values


def test_set_opcodes_of_stalled_instruction():
    block = PioBlock([0x80A0, SET_PINS | 3, 2], [StateMachineConfig()])  # pull block
    outputs(block, 5)
    block.set_opcodes(0, SET_PINS | 2)

    assert outputs(block, 2) == [2, 3]


def test_set_opcodes_during_delay():
    block = PioBlock([SET_PINS | 1 | 0x400], [StateMachineConfig()])
    outputs(block, 2)
    block.set_opcodes(0, SET_PINS | 2)

    assert outputs(block, 5) == [1, 1, 1, 2, 2]


def test_set_opcodes_during_irq_wait():
    block = PioBlock(
        [0xC220, SET_PINS | 1, 2],  # irq wait 0 [2] / set pins, 1 / jmp 2
        [StateMachineConfig()],
    )
    outputs(block, 3)
    block.set_opcodes(0, NOP)
    block.clear_irq_flags(1)

    assert outputs(block, 5) == [0, 0, 0, 1, 1]


def test_set_opcodes_affects_all_state_machines():
    block = PioBlock(
        [SET_PINS | 1], [StateMachineConfig(set_base=0), StateMachineConfig(set_base=8)]
    )
    assert outputs(block, 1) == [0x101]
    block.set_opcodes(0, SET_PINS | 2)

    assert outputs(block, 1) == [0x202]


def test_set_opcodes_extends_program():
    block = PioBlock([SET_PINS | 1], [StateMachineConfig()])
    block.set_opcodes(4, SET_PINS | 2, SET_PINS | 3)
    assert block.state.opcodes == (0xE001, None, None, None, 0xE002, 0xE003)

    assert outputs(block, 2) == [1, 1]  # Still wraps at the end of the original program
    block.execute(0, 4)  # jmp 4
    assert outputs(block, 3) == [1, 2, 3]

    block.execute(0, 1)  # jmp 1
    block.step()
    with pytest.raises(EmulationError, match="address 1"):
        block.step()


@pytest.mark.parametrize(
    "address, opcodes",
    [(0, []), (-1, [NOP]), (32, [NOP]), (31, [NOP, NOP]), (0, [-1]), (0, [0x10000])],
)
def test_set_opcodes_validation(address: int, opcodes: List[int]):
    with pytest.raises(ValueError):
        PioBlock([NOP], [StateMachineConfig()]).set_opcodes(address, *opcodes)


@pytest.mark.parametrize(
    "steps, settings, expected_values",
    [
        pytest.param(1, {"wrap_top": 1}, [2, 1, 2, 1], id="wrap top is next"),
        pytest.param(2, {"wrap_top": 2}, [3, 1, 2, 3], id="other wrap top"),
        pytest.param(3, {"wrap_target": 2}, [4, 3, 4, 3], id="wrap target"),
        pytest.param(4, {"set_base": 2}, [4, 8, 12, 16], id="set base"),
        pytest.param(4, {"set_count": 1}, [5, 4, 5, 4], id="set count"),
    ],
)
def test_configure(steps: int, settings, expected_values: List[int]):
    block = PioBlock(COUNT, [StateMachineConfig()])
    outputs(block, steps)
    block.configure(0, **settings)

    assert outputs(block, 4) == expected_values


def test_configure_past_the_wrap_address():
    block = PioBlock(COUNT + [5, SET_PINS | 6], [StateMachineConfig(wrap_top=3)])
    outputs(block, 3)
    block.configure(0, wrap_top=1)
    block.set_opcodes(4, SET_PINS | 5)

    assert outputs(block, 3) == [4, 5, 6]


def test_configure_only_affects_the_given_state_machine():
    block = PioBlock([SET_PINS | 1], [StateMachineConfig()] * 2)
    block.configure(1, set_base=4)

    assert outputs(block, 1) == [0x11]
    assert block.state.configs[0].set_base == 0
    assert block.state.configs[1].set_base == 4


def test_configure_auto_push_while_running():
    block = PioBlock([0x4028], [StateMachineConfig(push_threshold=8)])  # in x, 8
    outputs(block, 1)
    block.configure(0, auto_push=True)
    outputs(block, 2)

    state = block.state.state_machines[0]
    assert len(state.receive_fifo) == 2

    block.configure(0, auto_push=False)
    outputs(block, 2)

    state = block.state.state_machines[0]
    assert len(state.receive_fifo) == 2
    assert state.input_shift_register.counter == 16


def test_configure_auto_push_ends_stall():
    block = PioBlock(
        [0x4028], [StateMachineConfig(auto_push=True, push_threshold=8)]
    )  # in x, 8
    outputs(block, 4)
    assert block.step().state_machines[0].activity is Activity.STALLED

    block.configure(0, auto_push=False)

    assert block.step().state_machines[0].activity is Activity.EXECUTED


def test_configure_auto_pull_refills_during_the_same_cycle():
    block = PioBlock([0x6008], [StateMachineConfig(out_count=8)])  # out pins, 8
    outputs(block, 2)
    block.put(0, 0x0804_0201)
    block.configure(0, auto_pull=True)

    assert outputs(block, 5) == [0, 1, 2, 4, 8]


@pytest.mark.parametrize("before, after", [(0, 3), (3, 0)])
def test_configure_side_set_count_during_irq_wait(before: int, after: int):
    def wait_and_count_cycles(side_set_count: int) -> int:
        block = PioBlock(
            [
                0xC720,
                SET_PINS | 1,
                2,
            ],  # irq wait 0 with bits 00111 / set pins, 1 / jmp 2
            [StateMachineConfig(side_set_base=8, side_set_count=before)],
        )
        outputs(block, 3)
        block.configure(0, side_set_count=side_set_count)
        block.clear_irq_flags(1)
        return [value & 1 for value in outputs(block, 12)].index(1)

    assert wait_and_count_cycles(after) == wait_and_count_cycles(before)


def test_configure_jmp_pin():
    block = PioBlock(
        [0x00C0, SET_PINS | 1, 2],  # jmp pin, 0 / set pins, 1 / jmp 2
        [StateMachineConfig(jmp_pin=8)],
        initial_state=BlockState(input_values=0x100, pin_directions=0xFF),
    )
    assert outputs(block, 5) == [0] * 5
    block.configure(0, jmp_pin=9)

    assert outputs(block, 2) == [0, 1]


@pytest.mark.parametrize(
    "before, after",
    [
        pytest.param({}, {"fifo_join_tx": True}, id="join transmit"),
        pytest.param({}, {"fifo_join_rx": True}, id="join receive"),
        pytest.param({"fifo_join_tx": True}, {"fifo_join_tx": False}, id="separate"),
        pytest.param(
            {"fifo_join_tx": True},
            {"fifo_join_tx": False, "fifo_join_rx": True},
            id="the other one",
        ),
    ],
)
def test_configure_joining_discards_fifo_contents(before, after):
    block = PioBlock([NOP], [StateMachineConfig(**before)])
    block.put(0, 1)
    block.configure(0, **after)
    block.step()

    assert not block.state.state_machines[0].transmit_fifo
    assert not block.state.state_machines[0].receive_fifo


def test_configure_joining_makes_room():
    block = PioBlock([NOP], [StateMachineConfig()])
    block.configure(0, fifo_join_tx=True)

    assert [block.put(0, value) for value in range(9)] == [True] * 8 + [False]


def test_configure_joining_ends_stall():
    block = PioBlock(
        [0x8020],  # push block
        [StateMachineConfig()],
        initial_state=BlockState(
            state_machines={0: State(receive_fifo=deque([1, 2, 3, 4]))}
        ),
    )
    assert block.step().state_machines[0].activity is Activity.STALLED
    block.configure(0, fifo_join_rx=True)

    assert block.step().state_machines[0].activity is Activity.EXECUTED
    assert not block.state.state_machines[0].receive_fifo


def test_configure_other_settings_keeps_fifo_contents():
    block = PioBlock([NOP], [StateMachineConfig(fifo_join_tx=True)])
    block.put(0, 1)
    block.configure(0, fifo_join_tx=True, pull_threshold=8)
    block.step()

    assert block.state.state_machines[0].transmit_fifo == deque([1])


@pytest.mark.parametrize(
    "opcode, settings, expected_values",
    [
        pytest.param(SET_PINS | 21, {"set_base": 2}, 0b1010101, id="set base"),
        pytest.param(SET_PINS | 21, {"out_base": 2}, 0b0010101, id="out base"),
        pytest.param(0xA001, {"out_base": 2}, 0b1010101, id="mov, out base"),
        pytest.param(0xA001, {"set_base": 2}, 0b0010101, id="mov, set base"),
        pytest.param(
            0xA001,
            {"inline_out_en": True, "out_en_sel": 1},
            0b0010101,
            id="enable bit is only used by new writes",
        ),
    ],
)
def test_configure_pins_of_sticky_write(opcode, settings, expected_values):
    block = PioBlock(
        [opcode, NOP],
        [StateMachineConfig(out_count=5, out_sticky=True, wrap_target=1)],
        initial_state=BlockState(state_machines={0: State(x_register=21)}),
    )
    outputs(block, 3)
    block.configure(0, **settings)

    assert outputs(block, 1) == [expected_values]


def test_configure_pins_of_sticky_write_to_no_pins():
    block = PioBlock(
        [0xE09F, NOP],  # set pindirs, 31
        [StateMachineConfig(set_count=0, out_sticky=True, wrap_target=1)],
    )
    block.step()
    assert block.state.pin_directions == 0
    block.configure(0, set_count=2)
    block.step()

    assert block.state.pin_directions == 0b11
    assert block.state.output_values == 0


def test_configure_pin_count_of_sticky_write():
    # State machine 0 writes 0 and 31 in turn, while 1 writes 21 once
    block = PioBlock(
        [SET_PINS, SET_PINS | 31, SET_PINS | 21, NOP],
        [
            StateMachineConfig(wrap_top=1),
            StateMachineConfig(start=2, wrap_target=3, out_sticky=True),
        ],
    )
    assert outputs(block, 4) == [21] * 4
    block.configure(1, set_count=2)

    assert outputs(block, 4) == [0b00001, 0b11101, 0b00001, 0b11101]


def test_configure_sticky_off_and_on():
    # State machine 0 writes 0 and 31 in turn, while 1 writes 21 once
    block = PioBlock(
        [SET_PINS, SET_PINS | 31, SET_PINS | 21, NOP],
        [
            StateMachineConfig(wrap_top=1),
            StateMachineConfig(start=2, wrap_target=3, out_sticky=True),
        ],
    )
    assert outputs(block, 4) == [21] * 4
    block.configure(1, out_sticky=False)
    assert outputs(block, 2) == [0, 31]
    block.configure(1, out_sticky=True)
    assert outputs(block, 2) == [0, 31]


def test_configure_sticky_off_while_stopped():
    block = PioBlock(
        [SET_PINS, SET_PINS | 31, SET_PINS | 21, NOP],
        [
            StateMachineConfig(wrap_top=1),
            StateMachineConfig(start=2, wrap_target=3, out_sticky=True),
        ],
    )
    block.step()
    block.stop(1)
    assert outputs(block, 3) == [21] * 3
    block.configure(1, out_sticky=False)

    assert outputs(block, 2) == [0, 31]
    assert block.state.state_machines[1].sticky_write is None


def test_configure_while_stopped():
    block = PioBlock(COUNT, [StateMachineConfig()])
    block.stop()
    block.configure(0, set_base=1, wrap_top=1)
    assert outputs(block, 2) == [0, 0]
    block.start()

    assert outputs(block, 4) == [2, 4, 2, 4]


@pytest.mark.parametrize(
    "settings",
    [{"set_base": 32}, {"unknown": 1}, {"start": 1}, {"clock_divider": 2}],
)
def test_configure_validation(settings):
    block = PioBlock([NOP], [StateMachineConfig()])
    before = block.state

    with pytest.raises(ValueError, match=r"configure\(\)"):
        block.configure(0, **settings)

    assert block.state is before


def test_opcodes_and_settings_are_part_of_the_state():
    block = PioBlock(COUNT, [StateMachineConfig()])
    outputs(block, 1)
    saved = block.state

    block.set_opcodes(1, SET_PINS | 9)
    block.configure(0, set_base=4)
    changed = block.state
    assert outputs(block, 2) == [0x91, 0x31]

    block.state = saved
    assert outputs(block, 2) == [2, 3]

    block.state = changed
    assert outputs(block, 2) == [0x91, 0x31]


def test_opcodes_and_settings_of_initial_state_are_replaced():
    earlier = PioBlock(COUNT, [StateMachineConfig()])
    outputs(earlier, 2)

    block = PioBlock(
        [NOP, NOP, SET_PINS | 9],
        [StateMachineConfig(set_base=4)],
        initial_state=earlier.state,
    )

    assert outputs(block, 1) == [0x92]


def test_state_without_settings_is_rejected():
    block = PioBlock([NOP], [StateMachineConfig()])

    with pytest.raises(ValueError):
        block.state = BlockState(
            state_machines=block.state.state_machines, controls=block.state.controls
        )


def test_patching_program_between_words():
    """Shifts out the bits of each word that are selected by patching, like the HUB75 example."""

    program = [
        0x80A0,  # pull block
        0x6061,  # out null, 1 - gets patched
        0x6001,  # out pins, 1
    ]
    block = PioBlock(program, [StateMachineConfig(out_count=1)])
    values = []

    for bit in (1, 2, 3, 4):
        block.set_opcodes(1, 0x6060 | bit)
        block.put(0, 0b01010)
        outputs(block, 3)
        values.append(block.state.output_values)

    assert values == [1, 0, 1, 0]
    assert block.state.state_machines[0].output_shift_register == ShiftRegister(0, 5)
