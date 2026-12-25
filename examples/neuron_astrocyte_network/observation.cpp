/**
 * @file observation.cpp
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

#include "observation.h"

#include <knp/synapse-traits/delta.h>

#include <optional>
#include <ostream>
#include <stdexcept>
#include <type_traits>
#include <variant>
#include <vector>

using DeltaProjection = knp::core::Projection<knp::synapse_traits::DeltaSynapse>;


AstrocyteState read_astrocyte_state(knp::core::Backend &backend, const knp::core::UID &astrocyte_uid)
{
    auto ranges = backend.get_network_data();
    for (auto &pop_it = *ranges.population_range.first, &pop_end = *ranges.population_range.second; pop_it != pop_end;
         ++pop_it)
    {
        knp::core::AllPopulationsVariant variant = *pop_it;
        auto state = std::visit(
            [&astrocyte_uid](const auto &population) -> std::optional<AstrocyteState>
            {
                using Model = typename std::decay_t<decltype(population)>::PopulationNeuronType;
                if constexpr (knp::neuron_traits::is_astrocyte_v<Model>)
                {
                    if (population.get_uid() == astrocyte_uid && population.size() != 0)
                    {
                        const auto &astrocyte = population[0];
                        const bool active = astrocyte.calcium_ >= astrocyte.modulation_threshold_;
                        const float multiplier = active ? astrocyte.active_weight_multiplier_ : 1.F;
                        float impact_threshold = 0.F;
                        float impact_sum_max = 0.F;
                        float impact_multiplier = 1.F;
                        if constexpr (std::is_same_v<Model, knp::neuron_traits::AstrocyteSimple>)
                        {
                            impact_threshold = astrocyte.impact_threshold_;
                        }
                        else
                        {
                            impact_sum_max = astrocyte.impact_sum_max_;
                            impact_multiplier = astrocyte.impact_multiplier_;
                        }
                        return AstrocyteState{
                            astrocyte.calcium_,
                            multiplier,
                            astrocyte.activation_count_,
                            astrocyte.last_impact_sum_,
                            astrocyte.accumulating_,
                            impact_threshold,
                            impact_sum_max,
                            impact_multiplier};
                    }
                }
                return std::nullopt;
            },
            variant);
        if (state.has_value()) return *state;
    }
    throw std::runtime_error("Astrocyte population was not found among the populations loaded into the backend.");
}


std::vector<float> read_projection_weights(knp::core::Backend &backend, const knp::core::UID &projection_uid)
{
    auto ranges = backend.get_network_data();
    for (auto &proj_it = *ranges.projection_range.first, &proj_end = *ranges.projection_range.second;
         proj_it != proj_end; ++proj_it)
    {
        knp::core::AllProjectionsVariant variant = *proj_it;
        if (auto *delta_proj = std::get_if<DeltaProjection>(&variant); delta_proj != nullptr)
        {
            if (delta_proj->get_uid() == projection_uid)
            {
                std::vector<float> weights;
                weights.reserve(delta_proj->size());
                for (const auto &synapse : *delta_proj)
                {
                    weights.push_back(std::get<knp::core::synapse_data>(synapse).weight_);
                }
                return weights;
            }
        }
    }
    throw std::runtime_error("Projection was not found among the projections loaded into the backend.");
}


void write_simulation_results(std::ostream &stream, const std::vector<SimulationStep> &results)
{
    stream << "Step,PreSpikeCount,Post1GroupASpikeCount,Post1GroupBSpikeCount,Post2SpikeCount,"
           << "Astro1_Ca,Astro1_Multiplier,Astro1_Activations,"
           << "Astro2_Ca,Astro2_Multiplier,Astro2_Activations,"
           << "Astro3_Ca,Astro3_Multiplier,Astro3_Activations,"
           << "PreToPost1A_S0,PreToPost1A_S1,PreToPost1A_S2,PreToPost1A_S3,PreToPost1A_S4,PreToPost1A_S5,"
           << "Post1LoopB_S0,Post1LoopB_S1,Post1LoopB_S2,Post1LoopB_S3,"
           << "Astro1_ImpactSum,Astro1_Accumulating,Astro1_ImpactThreshold,"
           << "Astro2_ImpactSum,Astro2_Accumulating,Astro2_ImpactThreshold,"
           << "Astro3_ImpactSum,Astro3_Accumulating,Astro3_ImpactSumMax,Astro3_ImpactMultiplier" << std::endl;
    for (const auto &result : results)
    {
        stream << result.step_ << ',' << result.pre_spike_count_ << ',' << result.post1_group_a_spike_count_ << ','
               << result.post1_group_b_spike_count_ << ',' << result.post2_spike_count_ << ','
               << result.astro1_.calcium_ << ',' << result.astro1_.multiplier_ << ','
               << result.astro1_.activation_count_ << ',' << result.astro2_.calcium_ << ','
               << result.astro2_.multiplier_ << ',' << result.astro2_.activation_count_ << ','
               << result.astro3_.calcium_ << ',' << result.astro3_.multiplier_ << ','
               << result.astro3_.activation_count_;
        for (float weight : result.pre_to_post1_a_weights_) stream << ',' << weight;
        for (float weight : result.post1_loop_b_weights_) stream << ',' << weight;
        stream << ',' << result.astro1_.impact_sum_ << ',' << result.astro1_.accumulating_ << ','
               << result.astro1_.impact_threshold_ << ',' << result.astro2_.impact_sum_ << ','
               << result.astro2_.accumulating_ << ',' << result.astro2_.impact_threshold_ << ','
               << result.astro3_.impact_sum_ << ',' << result.astro3_.accumulating_ << ','
               << result.astro3_.impact_sum_max_ << ',' << result.astro3_.impact_multiplier_ << std::endl;
    }
}
