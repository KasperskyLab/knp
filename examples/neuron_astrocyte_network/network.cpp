/**
 * @file network.cpp
 * @brief Construction of the neuron and astrocyte populations and projections.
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

#include "network.h"

#include <knp/core/astrocyte_tags.h>
#include <knp/framework/projection/synapse_generators.h>
#include <knp/framework/tags/name.h>
#include <knp/neuron-traits/astrocyte_nonlinear.h>
#include <knp/neuron-traits/astrocyte_simple.h>
#include <knp/neuron-traits/blifat.h>
#include <knp/synapse-traits/delta.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

using DeltaProjection = knp::core::Projection<knp::synapse_traits::DeltaSynapse>;
using BLIFATPopulation = knp::core::Population<knp::neuron_traits::BLIFATNeuron>;
using SimpleAstrocyte = knp::neuron_traits::AstrocyteSimple;
using NonlinearAstrocyte = knp::neuron_traits::AstrocyteNonlinear;

constexpr auto input_weight_min = 1.0F;
constexpr auto input_weight_max = 2.0F;
constexpr auto pre_loop_weight_min = 0.0005F;
constexpr auto pre_loop_weight_max = 0.0015F;
constexpr auto synapse_weight_min = 0.05F;
constexpr auto synapse_weight_max = 0.09F;


inline knp::neuron_traits::neuron_parameters<knp::neuron_traits::BLIFATNeuron> neuron_generator(
    size_t /*index*/)  // NOLINT(readability/casting)
{
    return knp::neuron_traits::neuron_parameters<knp::neuron_traits::BLIFATNeuron>{};
}


inline std::vector<size_t> index_range(size_t n)
{
    std::vector<size_t> result(n);
    std::iota(result.begin(), result.end(), 0);
    return result;
}


inline std::mt19937 &weight_rng()
{
    static std::mt19937 generator(42);
    return generator;
}


inline auto random_synapse_parameters(float weight_min, float weight_max, uint32_t delay = 1)
{
    return [weight_min, weight_max, delay](size_t, size_t) -> DeltaProjection::SynapseParameters
    {
        std::uniform_real_distribution<float> distribution(weight_min, weight_max);
        const float weight = distribution(weight_rng());
        return {weight, delay, knp::synapse_traits::OutputType::EXCITATORY};
    };
}


inline auto identity_gen_random(float weight_min, float weight_max, uint32_t delay = 1)
{
    return [weight_min, weight_max, delay](size_t index) -> std::optional<DeltaProjection::Synapse>
    {
        std::uniform_real_distribution<float> distribution(weight_min, weight_max);
        const float weight = distribution(weight_rng());
        return DeltaProjection::Synapse{{weight, delay, knp::synapse_traits::OutputType::EXCITATORY}, index, index};
    };
}


namespace
{

constexpr size_t pre_size = 3;
constexpr size_t post1_size = 4;
constexpr size_t post2_size = 5;


/**
 * @brief Identifiers of the neuron populations.
 */
struct NetworkPopulations
{
    knp::core::UID pre_uid_;
    knp::core::UID post1_uid_;
    knp::core::UID post2_uid_;
};


/**
 * @brief Projection identifiers for astrocyte connections, input and observation.
 */
struct NetworkProjections
{
    knp::core::UID input_uid_;
    knp::core::UID pre_to_post1_a_uid_;
    knp::core::UID post1_loop_a_uid_;
    knp::core::UID pre_to_post1_b_uid_;
    knp::core::UID post1_loop_b_uid_;
    knp::core::UID pre_to_post2_uid_;
    knp::core::UID post2_loop_uid_;
};


/**
 * @brief Add the three BLIFAT populations to the network.
 * @param network network to populate.
 * @return Identifiers of the created populations.
 */
NetworkPopulations create_neuron_populations(knp::framework::Network &network)
{
    struct PopulationConfig
    {
        std::string name_;
        size_t size_;
    };
    const std::vector<PopulationConfig> population_configs = {
        {"pre", pre_size}, {"post1", post1_size}, {"post2", post2_size}};
    std::vector<knp::core::UID> population_uids;
    population_uids.reserve(population_configs.size());
    for (const auto &config : population_configs)
    {
        BLIFATPopulation population{neuron_generator, config.size_};
        knp::framework::tags::set_name(population, config.name_);
        population_uids.push_back(population.get_uid());
        network.add_population(std::move(population));
    }
    return {population_uids[0], population_uids[1], population_uids[2]};
}


/**
 * @brief Add the input projection and connections between neuron populations.
 * @param network network to connect.
 * @param populations neuron population identifiers.
 * @return Projection identifiers for astrocytes, input and observation.
 */
NetworkProjections create_neuron_projections(knp::framework::Network &network, const NetworkPopulations &populations)
{
    const std::vector<size_t> pre_all = index_range(pre_size);
    // Post1 neurons 0 and 1 form group A; neurons 2 and 3 form group B.
    const std::vector<size_t> post1_group_a = {0, 1};
    const std::vector<size_t> post1_group_b = {2, 3};
    const std::vector<size_t> post2_all = index_range(post2_size);

    const auto &pre_uid = populations.pre_uid_;
    const auto &post1_uid = populations.post1_uid_;
    const auto &post2_uid = populations.post2_uid_;

    DeltaProjection input_projection{
        knp::core::UID{false}, pre_uid, identity_gen_random(input_weight_min, input_weight_max), pre_size};
    const auto input_uid = input_projection.get_uid();
    knp::framework::tags::set_name(input_projection, "input");
    network.add_projection(std::move(input_projection));

    const knp::core::UID pre_loop_uid;
    const knp::core::UID pre_to_post1_a_uid;
    const knp::core::UID post1_loop_a_uid;
    const knp::core::UID pre_to_post1_b_uid;
    const knp::core::UID post1_loop_b_uid;
    const knp::core::UID pre_to_post2_uid;
    const knp::core::UID post2_loop_uid;

    struct ProjectionConfig
    {
        std::string name_;
        knp::core::UID uid_;
        knp::core::UID from_uid_;
        knp::core::UID to_uid_;
        const std::vector<size_t> &from_indices_;
        const std::vector<size_t> &to_indices_;
        float weight_min_;
        float weight_max_;
    };

    // Projection order determines which synapses receive each random weight.
    const std::vector<ProjectionConfig> projection_configs = {
        {"pre_loop", pre_loop_uid, pre_uid, pre_uid, pre_all, pre_all, pre_loop_weight_min, pre_loop_weight_max},
        {"pre_to_post1_a", pre_to_post1_a_uid, pre_uid, post1_uid, pre_all, post1_group_a, synapse_weight_min,
         synapse_weight_max},
        {"post1_loop_a", post1_loop_a_uid, post1_uid, post1_uid, post1_group_a, post1_group_a, synapse_weight_min,
         synapse_weight_max},
        {"pre_to_post1_b", pre_to_post1_b_uid, pre_uid, post1_uid, pre_all, post1_group_b, synapse_weight_min,
         synapse_weight_max},
        {"post1_loop_b", post1_loop_b_uid, post1_uid, post1_uid, post1_group_b, post1_group_b, synapse_weight_min,
         synapse_weight_max},
        {"pre_to_post2", pre_to_post2_uid, pre_uid, post2_uid, pre_all, post2_all, synapse_weight_min,
         synapse_weight_max},
        {"post2_loop", post2_loop_uid, post2_uid, post2_uid, post2_all, post2_all, synapse_weight_min,
         synapse_weight_max}};

    for (const auto &config : projection_configs)
    {
        const auto from_size = network.get_population<knp::neuron_traits::BLIFATNeuron>(config.from_uid_).size();
        const auto to_size = network.get_population<knp::neuron_traits::BLIFATNeuron>(config.to_uid_).size();
        const auto parameters_generator = random_synapse_parameters(config.weight_min_, config.weight_max_);
        DeltaProjection projection{
            config.uid_, config.from_uid_, config.to_uid_,
            knp::framework::projection::synapse_generators::index_based<knp::synapse_traits::DeltaSynapse>(
                from_size, to_size,
                [&config, parameters_generator](
                    size_t from, size_t to) -> std::optional<DeltaProjection::SynapseParameters>
                {
                    if (std::find(config.from_indices_.begin(), config.from_indices_.end(), from) ==
                            config.from_indices_.end() ||
                        std::find(config.to_indices_.begin(), config.to_indices_.end(), to) == config.to_indices_.end())
                        return std::nullopt;
                    return parameters_generator(from, to);
                }),
            from_size * to_size};
        knp::framework::tags::set_name(projection, config.name_);
        network.add_projection(std::move(projection));
    }

    return {
        input_uid,

        pre_to_post1_a_uid, post1_loop_a_uid,

        pre_to_post1_b_uid, post1_loop_b_uid,

        pre_to_post2_uid,   post2_loop_uid,
    };
}


/**
 * @brief Add astrocytes and assign their controlled projections.
 * @param network network to populate.
 * @param projections projection identifiers.
 * @return Astrocyte population identifiers.
 */
std::vector<knp::core::UID> create_astrocyte_populations(
    knp::framework::Network &network, const NetworkProjections &projections)
{
    enum class AstrocyteModel
    {
        simple,
        nonlinear
    };

    struct AstrocyteConfig
    {
        AstrocyteModel model_;
        std::string name_;
        float weight_multiplier_;
        std::vector<knp::core::UID> modulated_projection_uids_;
    };

    const std::vector<AstrocyteConfig> astrocyte_configs = {
        {AstrocyteModel::simple,
         "astro1",
         astro_weight_multipliers[0],
         {projections.pre_to_post1_a_uid_, projections.post1_loop_a_uid_}},
        {AstrocyteModel::simple, "astro2", astro_weight_multipliers[1], {projections.pre_to_post1_b_uid_}},
        {AstrocyteModel::nonlinear,
         "astro3",
         astro_weight_multipliers[2],
         {projections.pre_to_post2_uid_, projections.post2_loop_uid_}}};

    std::vector<knp::core::UID> astrocyte_uids;
    astrocyte_uids.reserve(astrocyte_configs.size());

    for (const auto &config : astrocyte_configs)
    {
        const knp::core::UID astrocyte_uid;
        const auto add_astrocyte = [&network, &config](auto population)
        {
            population[0].active_weight_multiplier_ = config.weight_multiplier_;
            knp::framework::tags::set_name(population, config.name_);
            population.get_tags()[knp::core::tags::astrocyte_modulated_projections_tag] =
                config.modulated_projection_uids_;
            network.add_population(std::move(population));
        };
        if (AstrocyteModel::simple == config.model_)
        {
            add_astrocyte(knp::core::Population<SimpleAstrocyte>{
                astrocyte_uid,
                [](size_t /*index*/) { return knp::neuron_traits::neuron_parameters<SimpleAstrocyte>{}; }, 1});
        }
        else
        {
            add_astrocyte(knp::core::Population<NonlinearAstrocyte>{
                astrocyte_uid,
                [](size_t /*index*/) { return knp::neuron_traits::neuron_parameters<NonlinearAstrocyte>{}; }, 1});
        }
        astrocyte_uids.push_back(astrocyte_uid);
    }
    return astrocyte_uids;
}

}  // namespace


NetworkDescription make_network()
{
    knp::framework::Network network;
    const auto populations = create_neuron_populations(network);
    const auto projections = create_neuron_projections(network, populations);
    auto astrocyte_uids = create_astrocyte_populations(network, projections);
    const auto pre_population_size =
        network.get_population<knp::neuron_traits::BLIFATNeuron>(populations.pre_uid_).size();
    const auto post1_population_size =
        network.get_population<knp::neuron_traits::BLIFATNeuron>(populations.post1_uid_).size();
    const auto post2_population_size =
        network.get_population<knp::neuron_traits::BLIFATNeuron>(populations.post2_uid_).size();

    return {
        std::move(network),

        populations.pre_uid_,
        pre_population_size,

        populations.post1_uid_,
        post1_population_size,

        populations.post2_uid_,
        post2_population_size,

        projections.input_uid_,

        std::move(astrocyte_uids),

        projections.pre_to_post1_a_uid_,
        projections.post1_loop_b_uid_,
    };
}
