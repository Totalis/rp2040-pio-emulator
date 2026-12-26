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
from typing import List

import pytest

from pioemu import StateMachineControl


def clocked_cycles(
    control: StateMachineControl, clock_cycles: int, start: int = 0
) -> List[int]:
    clocked = []

    for clock in range(start, start + clock_cycles):
        if control.is_clocked(clock):
            clocked.append(clock)
        control = control.advance_clock(clock)

    return clocked


@pytest.mark.parametrize(
    "clock_divider, expected_cycles",
    [  # Measured on the RP2040
        (1, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
        (2, [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]),
        (1.5, [0, 1, 2, 4, 5, 7, 8, 10, 11, 13]),
        (2.5, [0, 2, 4, 7, 9, 12, 14, 17, 19, 22]),
        (1.25, [0, 1, 2, 3, 4, 6, 7, 8, 9, 11]),
        (1 + 255 / 256, [0, 1, 2, 4, 6, 8, 10, 12, 14, 16]),
        (3 + 200 / 256, [0, 3, 6, 10, 14, 18, 21, 25, 29, 33]),
        (25.3, [0, 25, 50, 75, 100, 126, 151, 176, 202, 227]),
    ],
)
def test_clock_divider(clock_divider: float, expected_cycles: List[int]):
    control = StateMachineControl(clock_divider=clock_divider)

    assert clocked_cycles(control, 300)[:10] == expected_cycles


def test_largest_clock_divider():
    control = StateMachineControl(clock_divider=65536)

    assert clocked_cycles(control, 131073) == [0, 65536, 131072]


def test_restart_clock_divider():
    control = StateMachineControl(clock_divider=2.5)

    for clock in range(6):
        control = control.advance_clock(clock)

    control = control.restart_clock_divider(6)

    assert clocked_cycles(control, 11, start=6) == [7, 9, 11, 14, 16]


@pytest.mark.parametrize("clock_divider", [0, 0.5, 65537])
def test_invalid_clock_divider(clock_divider: float):
    with pytest.raises(ValueError):
        StateMachineControl(clock_divider=clock_divider)
