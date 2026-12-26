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
import dataclasses

import pytest

from pioemu import ShiftRegister, State
from pioemu.replacement import replace


@pytest.mark.parametrize(
    "changes",
    [{}, {"x_register": 5}, {"clock": 1, "output_shift_register": ShiftRegister(1, 2)}],
)
def test_replace_matches_the_one_for_dataclasses(changes):
    state = State(clock=7, y_register=3)

    result = replace(state, **changes)

    assert result == dataclasses.replace(state, **changes)
    assert repr(result) == repr(dataclasses.replace(state, **changes))
    assert result is not state


def test_replace_keeps_the_original():
    state = State(x_register=1)

    result = replace(replace(state, x_register=2), y_register=3)

    assert state == State(x_register=1)
    assert result == State(x_register=2, y_register=3)


def test_result_of_replace_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        replace(State(), x_register=1).x_register = 2
