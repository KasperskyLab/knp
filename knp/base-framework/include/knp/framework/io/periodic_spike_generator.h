/**
 * @file periodic_spike_generator.h
 * @brief Periodic single-spike input generator.
 * @license Apache 2.0
 * @copyright © 2026 AO Kaspersky Lab
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <knp/core/messaging/spike_message.h>
#include <knp/core/types.h>

#include <stdexcept>
#include <utility>


namespace knp::framework::io
{

/**
 * @brief Emit one spike at the given zero-based phase of each period.
 * @param period Number of steps in a cycle.
 * @param phase Step offset within each cycle.
 * @param label_at Callable returning a value representable as core::messaging::SpikeIndex for a zero-based cycle index.
 * @return Generator mapping a step to spike data. The callable is invoked only on emitting steps.
 * @throws std::invalid_argument If the period is zero or the phase is outside the cycle.
 */
template <typename LabelAt>
auto make_periodic_spike_generator(core::Step period, core::Step phase, LabelAt label_at)
{
    if (period == 0 || phase >= period) throw std::invalid_argument("Spike phase must be less than a nonzero period");

    return [period, phase, label_at = std::move(label_at)](core::Step step) mutable -> core::messaging::SpikeData
    {
        if (step % period != phase) return {};
        return {static_cast<core::messaging::SpikeIndex>(label_at(step / period))};
    };
}

}  // namespace knp::framework::io
