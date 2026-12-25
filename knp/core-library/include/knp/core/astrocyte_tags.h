/**
 * @file astrocyte_tags.h
 * @brief Tags for astrocyte-controlled projections.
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


/**
 * @brief Namespace for known tags.
 */
namespace knp::core::tags
{

/**
 * @brief Population tag storing `std::vector<knp::core::UID>` of observed and controlled delta-synapse projections.
 */
inline constexpr char astrocyte_modulated_projections_tag[] = "astrocyte_modulated_projections";

/**
 * @brief Projection tag storing original synapse weights as `std::vector<float>` in synapse order.
 */
inline constexpr char astrocyte_projection_weights_tag[] = "astrocyte_projection_weights";

}  // namespace knp::core::tags
