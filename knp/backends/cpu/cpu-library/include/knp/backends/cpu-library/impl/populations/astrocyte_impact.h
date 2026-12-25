/**
 * @file astrocyte_impact.h
 * @brief Signed synaptic impacts for astrocyte models.
 * @author Yuliya Tsybina
 * @date 2026
 * @license Apache 2.0
 * @copyright © 2026 Lobachevsky University
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <knp/core/messaging/synaptic_impact_message.h>

#include <spdlog/spdlog.h>


namespace knp::backends::cpu::populations::impl
{

/**
 * @brief Calculate the signed input value for an astrocyte.
 * @param impact incoming synaptic impact.
 * @return Signed impact value, or zero for ignored and unknown input types.
 */
inline float get_astrocyte_impact_value(const knp::core::messaging::SynapticImpact &impact)
{
    using OutputType = knp::synapse_traits::OutputType;
    switch (impact.synapse_type_)
    {
        case OutputType::EXCITATORY:
            return impact.impact_value_;
        case OutputType::INHIBITORY_CURRENT:
        case OutputType::INHIBITORY_CONDUCTANCE:
            return -impact.impact_value_;
        case OutputType::DOPAMINE:
        case OutputType::BLOCKING:
            return 0.F;
        default:
            SPDLOG_ERROR("Unhandled astrocyte synapse type: {}.", static_cast<int>(impact.synapse_type_));
            return 0.F;
    }
}

}  // namespace knp::backends::cpu::populations::impl
