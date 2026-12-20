/**
 * @file observation.h
 * @brief Reading astrocyte states and synapse weights from the backend.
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

#include <knp/core/backend.h>

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <vector>


/**
 * @brief Astrocyte values recorded by the simulation observer.
 */
struct AstrocyteState
{
    float calcium_;
    float multiplier_;
    uint64_t activation_count_;
    float impact_sum_;
    bool accumulating_;
    float impact_threshold_;
    float impact_sum_max_;
    float impact_multiplier_;
};


/**
 * @brief Network activity and state recorded at one simulation step.
 */
struct SimulationStep
{
    size_t step_;
    size_t pre_spike_count_;
    size_t post1_group_a_spike_count_;
    size_t post1_group_b_spike_count_;
    size_t post2_spike_count_;
    AstrocyteState astro1_;
    AstrocyteState astro2_;
    AstrocyteState astro3_;
    std::vector<float> pre_to_post1_a_weights_;
    std::vector<float> post1_loop_b_weights_;
};


/**
 * @brief Read the current state of an astrocyte population.
 * @param backend backend executing the network.
 * @param astrocyte_uid astrocyte population identifier.
 * @return Current astrocyte state, including the input sum before an activation reset.
 */
AstrocyteState read_astrocyte_state(knp::core::Backend &backend, const knp::core::UID &astrocyte_uid);


/**
 * @brief Read the synapse weights of a projection.
 * @param backend backend executing the network.
 * @param projection_uid projection identifier.
 * @return Synapse weights in projection order.
 */
std::vector<float> read_projection_weights(knp::core::Backend &backend, const knp::core::UID &projection_uid);


/**
 * @brief Write recorded simulation steps in CSV format.
 * @param stream output stream.
 * @param results recorded simulation steps.
 */
void write_simulation_results(std::ostream &stream, const std::vector<SimulationStep> &results);
