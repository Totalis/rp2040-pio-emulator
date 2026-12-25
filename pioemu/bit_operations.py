# Copyright 2025 Nathan Young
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


def reverse_bits_32(value):
    """Reverses the order of the least significant 32 bits of a value."""

    return int(f"{value & 0xFFFF_FFFF:032b}"[::-1], 2)


def update_bits_32(value, new_value, bit_position=0, bit_count=32):
    """Updates an existing value with up to 32 bits from another value.

    Any bits positioned after bit 31 wrap around to bit 0.
    """

    bit_mask = ((1 << bit_count) - 1) << bit_position
    new_bits = (new_value << bit_position) & bit_mask

    bit_mask |= bit_mask >> 32
    new_bits |= new_bits >> 32

    return ((value & ~bit_mask) | new_bits) & 0xFFFF_FFFF


def pin_mask_32(pin_base: int, pin_count: int) -> int:
    """Returns the bit mask of consecutive pins, which wrap after GPIO 31."""

    return update_bits_32(0, 0xFFFF_FFFF, pin_base, pin_count)
