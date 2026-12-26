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

from ..replacement import replace
from ..state import State


def irq_clear(flag: int, state: State) -> State:
    """Clears the IRQ flag."""

    return replace(state, irq_flags=state.irq_flags & ~(1 << flag))


def irq_set(flag: int, state: State) -> State:
    """Sets the IRQ flag."""

    return replace(state, irq_flags=state.irq_flags | (1 << flag))


def irq_set_and_wait(flag: int, opcode: int, state: State) -> State | None:
    """
    Sets the IRQ flag once and then stalls until it has been cleared.

    The instruction completes straight away, as far as the program counter is concerned, and leaves
    the state machine waiting. This is how it takes place on the hardware.
    """

    if state.irq_wait_opcode is None:
        return replace(irq_set(flag, state), irq_wait_opcode=opcode)

    if state.irq_flags & (1 << flag):
        return None

    return replace(state, irq_wait_opcode=None)


def wait_for_irq(flag: int, polarity: bool, state: State) -> State | None:
    """Stalls until the IRQ flag has the given polarity. It gets cleared when waiting for a one."""

    if bool(state.irq_flags & (1 << flag)) != polarity:
        return None

    return irq_clear(flag, state)
