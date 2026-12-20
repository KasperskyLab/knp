/**
 * @file network.h
 * @brief Network construction for the neuron and astrocyte example.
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

#include <knp/framework/network.h>

#include <cstddef>
#include <vector>


// Post1 neurons 0 and 1 form group A; neurons 2 and 3 form group B.
constexpr size_t pre_size = 3;
constexpr size_t post1_size = 4;
constexpr size_t post2_size = 5;

const std::vector<float> astro_weight_multipliers = {10.F, 8.F, 7.F};


/**
 * @brief Network with identifiers for the input and observers.
 */
struct NetworkDescription
{
    knp::framework::Network network_;
    knp::core::UID pre_uid_;
    knp::core::UID post1_uid_;
    knp::core::UID post2_uid_;
    knp::core::UID input_uid_;
    std::vector<knp::core::UID> astrocyte_uids_;
    knp::core::UID pre_to_post1_a_uid_;
    knp::core::UID post1_loop_b_uid_;
};


/**
 * @brief Create the neuron and astrocyte populations and their projections.
 * @return Constructed network with identifiers for the input and observers.
 */
NetworkDescription make_network();
