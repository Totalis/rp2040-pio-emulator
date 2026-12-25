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

from ..opcodes import Opcodes

IRQ_SET = 0xC000
IRQ_WAIT = 0xC020
IRQ_CLEAR = 0xC040
WAIT_0_IRQ = 0x2040
WAIT_1_IRQ = 0x20C0
REL = 0x10


def run(opcodes, cycles, initial_state=State(), **keywords):
    return [
        state
        for _, state in emulate(
            opcodes + [Opcodes.nop()] * 4,
            stop_when=clock_cycles_reached(cycles),
            initial_state=initial_state,
            **keywords,
        )
    ]


def cleared_from(clock, flags=0xFF):
    """Returns an irq_source that clears the flags during a single clock cycle."""

    def irq_source(state: State) -> int:
        return state.irq_flags & ~flags if state.clock == clock else state.irq_flags

    return irq_source


def set_from(clock, flags):
    """Returns an irq_source that sets the flags during a single clock cycle."""

    def irq_source(state: State) -> int:
        return state.irq_flags | flags if state.clock == clock else state.irq_flags

    return irq_source


@pytest.mark.parametrize(
    "opcode, irq_flags, expected_flags",
    [
        pytest.param(IRQ_SET | 0, 0x00, 0x01, id="irq 0"),
        pytest.param(IRQ_SET | 7, 0x01, 0x81, id="irq 7"),
        pytest.param(IRQ_SET | 2, 0x04, 0x04, id="irq 2 when already set"),
        pytest.param(IRQ_CLEAR | 2, 0xFF, 0xFB, id="irq clear 2"),
        pytest.param(IRQ_CLEAR | 2, 0x00, 0x00, id="irq clear 2 when not set"),
        pytest.param(IRQ_CLEAR | 0x20, 0x03, 0x02, id="irq clear 0 ignores wait bit"),
        pytest.param(WAIT_1_IRQ | 3, 0x0F, 0x07, id="wait 1 irq 3 clears the flag"),
        pytest.param(WAIT_0_IRQ | 3, 0xF7, 0xF7, id="wait 0 irq 3"),
    ],
)
def test_irq_flags(opcode, irq_flags, expected_flags):
    (state,) = run([opcode], 1, State(irq_flags=irq_flags))

    assert state.irq_flags == expected_flags
    assert state.program_counter == 1


@pytest.mark.parametrize(
    "opcode, irq_flags",
    [
        pytest.param(WAIT_1_IRQ | 3, 0xF7, id="wait 1 irq 3"),
        pytest.param(WAIT_0_IRQ | 3, 0x08, id="wait 0 irq 3"),
    ],
)
def test_wait_irq_stalls_when_condition_not_met(opcode, irq_flags):
    (state,) = run([opcode], 1, State(irq_flags=irq_flags, pin_values=0xFFFF_FFFF))

    assert state.irq_flags == irq_flags
    assert state.program_counter == 0


@pytest.mark.parametrize(
    "index, state_machine, expected_flag",
    [(0, 0, 0), (0, 2, 2), (3, 1, 0), (3, 2, 1), (6, 3, 5), (7, 1, 4)],
)
def test_relative_index(index, state_machine, expected_flag):
    (state,) = run([IRQ_SET | REL | index], 1, state_machine=state_machine)

    assert state.irq_flags == 1 << expected_flag

    (state,) = run(
        [WAIT_1_IRQ | REL | index],
        1,
        State(irq_flags=state.irq_flags),
        state_machine=state_machine,
    )

    assert state.irq_flags == 0
    assert state.program_counter == 1


@pytest.mark.parametrize("state_machine", [-1, 4])
def test_validation_of_state_machine(state_machine):
    with pytest.raises(ValueError):
        run([IRQ_SET], 1, state_machine=state_machine)


def test_flag_is_seen_by_next_instruction():
    states = run([IRQ_SET, WAIT_1_IRQ, WAIT_0_IRQ], 3)

    assert [state.program_counter for state in states] == [1, 2, 3]
    assert [state.irq_flags for state in states] == [1, 0, 0]


def test_irq_wait_advances_program_counter_before_waiting():
    states = run([IRQ_WAIT], 6, irq_source=cleared_from(4))

    assert [state.program_counter for state in states] == [1, 1, 1, 1, 1, 2]
    assert [state.irq_flags for state in states] == [1, 1, 1, 1, 0, 0]


def test_irq_wait_when_flag_already_set():
    states = run([IRQ_WAIT], 4, State(irq_flags=1), irq_source=cleared_from(2))

    assert [state.program_counter for state in states] == [1, 1, 1, 2]


def test_irq_wait_sets_flag_only_once():
    states = run([IRQ_WAIT], 5, irq_source=cleared_from(1))

    assert [state.irq_flags for state in states] == [1, 0, 0, 0, 0]


def test_irq_wait_ignores_other_flags():
    states = run([IRQ_WAIT | 1], 5, State(irq_flags=1), irq_source=cleared_from(2, 1))

    assert [state.program_counter for state in states] == [1] * 5


def test_delay_of_irq_wait_starts_after_waiting():
    states = run([IRQ_WAIT | 0x0300], 8, irq_source=cleared_from(3))

    assert [state.clock for state in states] == [1, 2, 3, 7, 8]
    assert [state.program_counter for state in states] == [1, 1, 1, 1, 2]


def test_side_set_is_applied_while_waiting():
    # irq wait 0 side 1 and nop side 0
    states = run([IRQ_WAIT | 0x1000], 4, irq_source=cleared_from(2), side_set_count=1)

    assert [state.pin_values for state in states] == [1, 1, 1, 0]


def test_irq_wait_when_wrapping_to_itself():
    states = [
        state
        for _, state in emulate(
            [IRQ_WAIT],
            stop_when=clock_cycles_reached(5),
            irq_source=cleared_from(1),
        )
    ]

    assert [state.irq_flags for state in states] == [1, 0, 1, 1, 1]


def test_irq_source_is_invoked_for_delay_cycles():
    clocks = []

    def irq_source(state: State) -> int:
        clocks.append(state.clock)
        return state.irq_flags

    # nop [3] and irq 0
    run([Opcodes.nop() | 0x0300, IRQ_SET], 6, irq_source=irq_source)

    assert clocks == [0, 1, 2, 3, 4, 5]


def test_flag_set_during_delay_cycles_is_not_missed():
    # nop [3] and wait 1 irq, 2
    states = run([Opcodes.nop() | 0x0300, WAIT_1_IRQ | 2], 5, irq_source=set_from(2, 4))

    assert states[-1].program_counter == 2
    assert states[-1].irq_flags == 0


def test_resuming_while_waiting():
    *_, state = run([IRQ_WAIT], 3)
    states = run([IRQ_WAIT], 5, state, irq_source=cleared_from(3))

    assert [state.program_counter for state in states] == [1, 2]


def test_irq_wait_ends_sooner_with_slow_clock():
    states = run([IRQ_WAIT], 6, irq_source=cleared_from(4), slow_clock=True)

    assert [state.program_counter for state in states] == [1, 1, 1, 1, 2, 3]
    assert [state.irq_flags for state in states] == [1, 1, 1, 1, 0, 0]


def test_irq_wait_with_relative_index_and_slow_clock():
    states = run(
        [IRQ_WAIT | REL | 1],
        5,
        State(irq_flags=0b0010),
        irq_source=cleared_from(3, 0b1000),
        state_machine=2,
        slow_clock=True,
    )

    assert [state.program_counter for state in states] == [1, 1, 1, 2, 3]


def test_delay_of_irq_wait_with_slow_clock():
    states = run([IRQ_WAIT | 0x0300], 7, irq_source=cleared_from(3), slow_clock=True)

    assert [state.clock for state in states] == [1, 2, 3, 6, 7]
    assert [state.program_counter for state in states] == [1, 1, 1, 1, 2]


def test_side_set_of_next_instruction_with_slow_clock():
    # irq wait 0 side 1 and nop side 0
    states = run(
        [IRQ_WAIT | 0x1000],
        3,
        irq_source=cleared_from(2),
        side_set_count=1,
        slow_clock=True,
    )

    assert [state.pin_values for state in states] == [1, 1, 0]


def test_stop_condition_sees_instruction_after_irq_wait_with_slow_clock():
    states = [
        state
        for _, state in emulate(
            [IRQ_WAIT, IRQ_SET | 5],
            stop_when=lambda opcode, state: opcode == IRQ_SET | 5 or state.clock > 9,
            irq_source=cleared_from(2),
            slow_clock=True,
        )
    ]

    assert [state.clock for state in states] == [1, 2]


@pytest.mark.parametrize("opcode", [WAIT_1_IRQ, WAIT_0_IRQ, IRQ_SET, IRQ_CLEAR])
def test_slow_clock_does_not_affect_other_instructions(opcode):
    keywords = {
        "irq_source": set_from(2, 1) if opcode == WAIT_1_IRQ else cleared_from(2)
    }
    initial_state = State(irq_flags=0 if opcode == WAIT_1_IRQ else 1)

    assert run([opcode], 5, initial_state, slow_clock=True, **keywords) == run(
        [opcode], 5, initial_state, **keywords
    )
