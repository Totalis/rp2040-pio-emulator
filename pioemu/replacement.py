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
from typing import Any, TypeVar

T = TypeVar("T")


def replace(instance: T, **changes: Any) -> T:
    """
    Creates a copy of the given dataclass instance with some of its fields changed.

    This is several times faster than dataclasses.replace(), which matters since the state is copied for
    each change. Unlike that function, it neither verifies the names of the fields nor invokes
    __post_init__(), so it is not suitable for values that come from the user.
    """

    copy = object.__new__(type(instance))

    # Assigning a new dictionary instead is faster still, but takes up twice the memory
    fields = copy.__dict__
    fields.update(instance.__dict__)
    fields.update(changes)

    return copy
