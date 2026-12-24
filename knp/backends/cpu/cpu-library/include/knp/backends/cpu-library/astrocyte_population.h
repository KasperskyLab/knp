/**
 * @file astrocyte_population.h
 * @brief CPU calculation of astrocyte populations and synaptic weight modulation.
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

#include <knp/core/astrocyte_tags.h>
#include <knp/core/message_endpoint.h>
#include <knp/core/messaging/messaging.h>
#include <knp/core/population.h>
#include <knp/core/projection.h>
#include <knp/neuron-traits/all_traits.h>
#include <knp/synapse-traits/delta.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "impl/populations/astrocyte_simple/astrocyte_simple_dispatcher.h"
#include "populations.h"


/**
 * @brief Namespace for CPU backend functions.
 */
namespace knp::backends::cpu
{

namespace populations::impl
{

/**
 * @brief Dispatch synaptic impacts to astrocytes.
 * @tparam AstrocyteType astrocyte model type.
 * @param pop astrocyte population.
 * @param messages incoming synaptic impact messages.
 * @param controlled_uids controlled projection UIDs, or nullptr if the population has no control tag.
 */
template <class AstrocyteType>
void impact_astrocyte_population(
    core::Population<AstrocyteType> &pop, const std::vector<core::messaging::SynapticImpactMessage> &messages,
    const std::vector<core::UID> *controlled_uids)
{
    for (const auto &message : messages)
    {
        const bool controlled = controlled_uids && std::find(
                                                       controlled_uids->begin(), controlled_uids->end(),
                                                       message.header_.sender_uid_) != controlled_uids->end();
        for (const auto &impact : message.impacts_)
        {
            if (controlled)
            {
                for (auto &astrocyte : pop) impact_neuron_dispatch(astrocyte, impact, message.is_forcing_);
            }
            else
            {
                impact_neuron_dispatch(pop[impact.postsynaptic_neuron_index_], impact, message.is_forcing_);
            }
        }
    }
}


/**
 * @brief Modulate a projection using its original synapse weights.
 * @param projection delta-synapse projection.
 * @param active whether the astrocyte has reached its modulation threshold.
 * @param multiplier multiplier applied to original weights.
 * @param min_weight minimum absolute weight for synapses with nonzero original weight.
 */
inline void modulate_astrocyte_projection(
    core::Projection<synapse_traits::DeltaSynapse> &projection, bool active, float multiplier, float min_weight)
{
    const auto &weights_tag = core::tags::astrocyte_projection_weights_tag;
    if (!projection.get_tags().exists(weights_tag))
    {
        std::vector<float> weights;
        weights.reserve(projection.size());
        for (const auto &synapse : projection) weights.push_back(std::get<core::synapse_data>(synapse).weight_);
        projection.get_tags()[weights_tag] = std::move(weights);
    }
    const auto &original_weights = projection.get_tags().get_tag<std::vector<float>>(weights_tag);
    size_t synapse_index = 0;
    for (auto &synapse : projection)
    {
        const float original_weight = synapse_index < original_weights.size() ? original_weights[synapse_index] : 0.F;
        const float modulated_weight = original_weight * multiplier;
        std::get<core::synapse_data>(synapse).weight_ =
            active && original_weight != 0.F
                ? std::copysign(std::max(std::abs(modulated_weight), min_weight), modulated_weight)
                : original_weight;
        ++synapse_index;
    }
}


/**
 * @brief Apply astrocyte modulation to the controlled projections.
 * @tparam AstrocyteType astrocyte model type.
 * @tparam ProjectionContainer backend projection container type.
 * @param pop astrocyte population.
 * @param container backend projection container.
 * @param target_uids controlled projection UIDs.
 */
template <class AstrocyteType, class ProjectionContainer>
void modulate_astrocyte_projections(
    const core::Population<AstrocyteType> &pop, ProjectionContainer &container,
    const std::vector<core::UID> &target_uids)
{
    for (size_t i = 0; i < pop.size(); ++i)
    {
        const auto &astrocyte = pop[i];
        const bool active = astrocyte.calcium_ >= astrocyte.modulation_threshold_;
        const float multiplier = active ? astrocyte.active_weight_multiplier_ : 1.F;
        const float min_weight = astrocyte.min_weight_;

        for (const auto &target_uid : target_uids)
        {
            for (auto &projection_wrap : container)
            {
                auto *projection = std::get_if<core::Projection<synapse_traits::DeltaSynapse>>(&projection_wrap.arg_);
                if (projection == nullptr || projection->get_uid() != target_uid) continue;
                modulate_astrocyte_projection(*projection, active, multiplier, min_weight);
            }
        }
    }
}

}  // namespace populations::impl


/**
 * @brief Calculate an astrocyte population and modulate its controlled projections.
 *
 * @tparam AstrocyteType astrocyte model type.
 * @tparam ProjectionContainer type of the projection container supplied by the backend.
 *
 * @param pop astrocyte population to calculate.
 * @param container backend projection container.
 * @param endpoint message endpoint used for loading and sending messages.
 * @param step_n current execution step number.
 *
 * @return spike message containing active astrocyte indices; its index list is empty if no astrocytes are active.
 */
template <class AstrocyteType, class ProjectionContainer>
std::optional<core::messaging::SpikeMessage> calculate_astrocyte_population(
    knp::core::Population<AstrocyteType> &pop, ProjectionContainer &container, knp::core::MessageEndpoint &endpoint,
    size_t step_n)
{
    std::vector<knp::core::messaging::SynapticImpactMessage> messages =
        endpoint.unload_messages<knp::core::messaging::SynapticImpactMessage>(pop.get_uid());
    knp::core::messaging::SpikeMessage message_out{{pop.get_uid(), step_n}, {}};

    const auto &tag = core::tags::astrocyte_modulated_projections_tag;
    const auto *controlled_uids =
        pop.get_tags().exists(tag) ? &pop.get_tags().template get_tag<std::vector<knp::core::UID>>(tag) : nullptr;
    populations::calculate_pre_impact_population_state(pop, 0, pop.size());
    populations::impl::impact_astrocyte_population(pop, messages, controlled_uids);
    populations::calculate_post_impact_population_state(pop, message_out, 0, pop.size());

    if (controlled_uids != nullptr) populations::impl::modulate_astrocyte_projections(pop, container, *controlled_uids);

    if (!message_out.neuron_indexes_.empty())
    {
        endpoint.send_message(message_out);
    }

    return message_out;
}

}  // namespace knp::backends::cpu
