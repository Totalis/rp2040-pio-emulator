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
from collections import deque
from dataclasses import replace
from typing import Callable, Deque, Tuple

from .state import State


class InputSynchronizer:
    """
    Models the time taken for the levels on the GPIO pins to be seen by a state machine.

    Incoming signals are seen two clock cycles late, due to the synchronizers, or immediately when
    those are bypassed. The state machine sees its own outputs four clock cycles after writing them,
    or two when bypassed. Please refer to the Output Priority (3.5.6.1) and Input Synchronisers
    (3.5.6.3) sections within the RP2040 Datasheet for more details.
    """

    def __init__(
        self,
        initial_state: State,
        input_source: Callable[[State], int] | None,
        bypass: int,
    ):
        """
        Parameters
        ----------
        initial_state : State
            The pins are taken to have been in this state beforehand.
        input_source : Callable[[State], int], optional
            Supplies the values present on the GPIO pins.
        bypass : int
            Bit mask of the GPIO pins whose synchronizers are bypassed.
        """

        self._input_source = input_source
        self._bypass = bypass

        # The latest states together with the clock cycle that each one started at. The oldest that
        # is needed started no more than three clock cycles ago.
        self._history: Deque[Tuple[int, State]] = deque(
            [(initial_state.clock, initial_state)], maxlen=4
        )

    def record(self, start: int, state: State) -> None:
        """Records the state that applies from the given clock cycle onwards."""

        self._history.append((start, state))

    def observe(self, state: State) -> State:
        """Returns the given state with the pin values that the state machine currently sees."""

        clock = state.clock

        # A pin written during one clock cycle has its new value in the state for the next
        pin_values = self._pin_values(outputs_at=clock - 3, inputs_at=clock - 2)

        if self._bypass:
            bypassed_values = self._pin_values(outputs_at=clock - 1, inputs_at=clock)
            pin_values = (pin_values & ~self._bypass) | (bypassed_values & self._bypass)

        return replace(state, pin_values=pin_values)

    def _pin_values(self, outputs_at: int, inputs_at: int) -> int:
        outputs = self._state_at(outputs_at)
        inputs = self._state_at(inputs_at)

        input_values = (
            self._input_source(inputs) if self._input_source else inputs.pin_values
        )

        return (outputs.pin_values & outputs.pin_directions) | (
            input_values & ~outputs.pin_directions
        )

    def _state_at(self, clock: int) -> State:
        """Returns the state at the given clock cycle, or the oldest one that is known."""

        _, state = next(
            (entry for entry in reversed(self._history) if entry[0] <= clock),
            self._history[0],
        )

        return replace(state, clock=max(clock, 0))
