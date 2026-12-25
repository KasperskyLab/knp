/**
 * @file astrocyte_sonata_test.cpp
 * @brief Tests for saving and restoring astrocyte networks and modulation.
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

#include <knp/backends/cpu-single-threaded/backend.h>
#include <knp/core/astrocyte_tags.h>
#include <knp/framework/sonata/network_io.h>
#include <knp/neuron-traits/all_traits.h>

#include <tests_common.h>

#include <algorithm>
#include <filesystem>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <highfive/highfive.hpp>


namespace
{

using Astrocyte = knp::neuron_traits::AstrocyteSimple;
using AstrocyteParameters = knp::neuron_traits::neuron_parameters<Astrocyte>;
using AstrocytePopulation = knp::core::Population<Astrocyte>;
using Neuron = knp::neuron_traits::BLIFATNeuron;
using NeuronPopulation = knp::core::Population<Neuron>;
using DeltaProjection = knp::core::Projection<knp::synapse_traits::DeltaSynapse>;

class TestingBackendST : public knp::backends::single_threaded_cpu::SingleThreadedCPUBackend
{
public:
    void _init() override { knp::backends::single_threaded_cpu::SingleThreadedCPUBackend::_init(); }
};


template <class Model>
void check_active_modulation_roundtrip(const std::filesystem::path &path)
{
    using Population = knp::core::Population<Model>;
    using Parameters = knp::neuron_traits::neuron_parameters<Model>;
    Parameters parameters;
    parameters.active_weight_multiplier_ = 2.F;
    if constexpr (std::is_same_v<Model, knp::neuron_traits::AstrocyteSimple>)
    {
        parameters.calcium_ = 1.F;
        parameters.calcium_step_ = 0.1F;
    }
    else
    {
        parameters.pulse_active_ = true;
        parameters.amplitude_ = parameters.amplitude_max_;
        parameters.pulse_time_ = 2.F * parameters.pulse_time_scale_;
    }
    Population population{[parameters](size_t) { return parameters; }, 1};
    NeuronPopulation neurons{[](size_t) { return knp::neuron_traits::neuron_parameters<Neuron>{}; }, 1};
    DeltaProjection projection{
        neurons.get_uid(), neurons.get_uid(),
        [](size_t index) -> std::optional<DeltaProjection::Synapse>
        {
            return DeltaProjection::Synapse{
                {0.1F * static_cast<float>(index + 1), 1, knp::synapse_traits::OutputType::EXCITATORY}, 0, 0};
        },
        3};
    const auto &tag = knp::core::tags::astrocyte_modulated_projections_tag;
    const auto &weights_tag = knp::core::tags::astrocyte_projection_weights_tag;
    population.get_tags()[tag] = std::vector<knp::core::UID>{projection.get_uid()};
    TestingBackendST original;
    original.load_populations({population});
    original.load_projections({projection});
    original._init();
    original._step();
    knp::framework::Network snapshot;
    snapshot.add_population(std::get<Population>(*original.begin_populations()));
    snapshot.add_population(std::move(neurons));
    snapshot.add_projection(std::get<DeltaProjection>(original.begin_projections()->arg_));
    std::filesystem::create_directory(path);
    knp::framework::sonata::save_network(snapshot, path);
    const auto restored = knp::framework::sonata::load_network(path);
    const auto &restored_population = restored.get_population<Model>(population.get_uid());
    ASSERT_TRUE(restored_population.get_tags().exists(tag));
    EXPECT_EQ(
        restored_population.get_tags().template get_tag<std::vector<knp::core::UID>>(tag),
        std::vector<knp::core::UID>{projection.get_uid()});
    const auto &restored_projection = restored.get_projection<knp::synapse_traits::DeltaSynapse>(projection.get_uid());
    ASSERT_TRUE(restored_projection.get_tags().exists(weights_tag));
    const auto &weights = restored_projection.get_tags().template get_tag<std::vector<float>>(weights_tag);
    ASSERT_EQ(weights.size(), projection.size());
    for (size_t index = 0; index < weights.size(); ++index)
        EXPECT_FLOAT_EQ(weights[index], std::get<knp::core::synapse_data>(projection[index]).weight_);

    TestingBackendST loaded;
    loaded.load_all_populations(restored.get_populations());
    loaded.load_all_projections(restored.get_projections());
    loaded._init();
    original._step();
    loaded._step();
    const auto &continued = std::get<DeltaProjection>(original.begin_projections()->arg_);
    const auto &reloaded = std::get<DeltaProjection>(loaded.begin_projections()->arg_);
    for (size_t index = 0; index < weights.size(); ++index)
    {
        EXPECT_FLOAT_EQ(
            std::get<knp::core::synapse_data>(reloaded[index]).weight_,
            std::get<knp::core::synapse_data>(continued[index]).weight_);
        EXPECT_FLOAT_EQ(
            std::get<knp::core::synapse_data>(reloaded[index]).weight_,
            weights[index] * parameters.active_weight_multiplier_);
    }
    const auto loaded_population = std::find_if(
        loaded.begin_populations(), loaded.end_populations(),
        [](const auto &value) { return std::holds_alternative<Population>(value); });
    ASSERT_NE(loaded_population, loaded.end_populations());
    auto &state = std::get<Population>(*loaded_population)[0];
    if constexpr (std::is_same_v<Model, knp::neuron_traits::AstrocyteSimple>)
        state.calcium_ = 0.F;
    else
        state.pulse_time_ = state.pulse_duration_ + state.dt_;
    loaded._step();
    for (size_t index = 0; index < weights.size(); ++index)
        EXPECT_FLOAT_EQ(std::get<knp::core::synapse_data>(reloaded[index]).weight_, weights[index]);
}

}  // namespace


class AstrocyteSonata : public ::testing::Test
{
protected:
    void SetUp() override
    {
        path_ = std::filesystem::current_path() / ("astrocyte-roundtrip-" + std::string(knp::core::UID{}));
        std::filesystem::create_directory(path_);
    }

    void TearDown() override
    {
        if (HasFailure()) return;
        ASSERT_EQ(path_.parent_path(), std::filesystem::current_path());
        ASSERT_EQ(path_.filename().string().find("astrocyte-roundtrip-"), 0);
        std::filesystem::remove_all(path_);
    }

    std::filesystem::path path_;
};


TEST_F(AstrocyteSonata, RoundTripParametersAndLegacyTypeId)
{
    AstrocyteParameters parameters;
    parameters.calcium_ = 33.F;
    parameters.rising_ = true;
    parameters.impact_sum_ = 9;
    parameters.last_impact_sum_ = 3.5F;
    parameters.accumulating_ = false;
    parameters.window_steps_ = 4;
    parameters.window_stride_ = 2;
    parameters.window_step_ = 4;
    parameters.window_position_ = 2;
    parameters.window_check_step_ = 1;
    parameters.impact_history_ = {-0.5F, 3.25F, 1.25F, 5.F};
    parameters.total_impact_ = 50;
    parameters.activation_count_ = 2;
    parameters.impact_sum_this_step_ = 3;
    parameters.calcium_max_ = 123.F;
    parameters.calcium_step_ = 2.F;
    parameters.modulation_threshold_ = 4.F;
    parameters.impact_threshold_ = 7;
    parameters.base_weight_ = 0.12F;
    parameters.active_weight_multiplier_ = 5.F;
    parameters.min_weight_ = 0.002F;
    parameters.max_weight_ = 3.F;
    AstrocytePopulation astrocytes{[parameters](size_t) { return parameters; }, 2};
    const auto uid = astrocytes.get_uid();
    NeuronPopulation neurons{[](size_t) { return knp::neuron_traits::neuron_parameters<Neuron>{}; }, 1};
    const auto neuron_uid = neurons.get_uid();
    DeltaProjection projection{
        neuron_uid, uid,
        [](size_t index) -> std::optional<DeltaProjection::Synapse> {
            return DeltaProjection::Synapse{{0.2F, 1, knp::synapse_traits::OutputType::EXCITATORY}, 0, index};
        },
        2};
    const auto projection_uid = projection.get_uid();
    astrocytes.get_tags()[knp::core::tags::astrocyte_modulated_projections_tag] =
        std::vector<knp::core::UID>{projection_uid};
    knp::framework::Network network;
    network.add_population(std::move(neurons));
    network.add_population(std::move(astrocytes));
    network.add_projection(std::move(projection));
    knp::framework::sonata::save_network(network, path_);

    {
        HighFive::File file((path_ / "network/populations.h5").string(), HighFive::File::ReadOnly);
        const auto ids =
            file.getGroup("nodes").getGroup(std::string(uid)).getDataSet("node_type_id").read<std::vector<size_t>>();
        ASSERT_EQ(ids.size(), 2);
        EXPECT_EQ(ids[0], 105);
        EXPECT_EQ(ids[1], 105);
    }
    auto restored = knp::framework::sonata::load_network(path_);
    ASSERT_EQ(restored.populations_count(), 2);
    ASSERT_EQ(restored.projections_count(), 1);
    const auto &restored_projection = restored.get_projection<knp::synapse_traits::DeltaSynapse>(projection_uid);
    EXPECT_EQ(restored_projection.get_presynaptic(), neuron_uid);
    EXPECT_EQ(restored_projection.get_postsynaptic(), uid);
    ASSERT_EQ(restored_projection.size(), 2);
    EXPECT_FLOAT_EQ(std::get<knp::core::synapse_data>(restored_projection[0]).weight_, 0.2F);
    EXPECT_EQ(std::get<knp::core::source_neuron_id>(restored_projection[0]), 0);
    EXPECT_EQ(std::get<knp::core::target_neuron_id>(restored_projection[1]), 1);
    const auto &population = restored.get_population<Astrocyte>(uid);
    ASSERT_EQ(population.size(), 2);
    ASSERT_TRUE(population.get_tags().exists(knp::core::tags::astrocyte_modulated_projections_tag));
    EXPECT_EQ(
        population.get_tags().get_tag<std::vector<knp::core::UID>>(
            knp::core::tags::astrocyte_modulated_projections_tag),
        std::vector<knp::core::UID>{projection_uid});
    EXPECT_FALSE(restored_projection.get_tags().exists(knp::core::tags::astrocyte_projection_weights_tag));
    for (const auto &actual : population)
    {
        EXPECT_FLOAT_EQ(actual.calcium_, parameters.calcium_);
        EXPECT_FLOAT_EQ(actual.calcium_max_, parameters.calcium_max_);
        EXPECT_FLOAT_EQ(actual.calcium_step_, parameters.calcium_step_);
        EXPECT_FLOAT_EQ(actual.modulation_threshold_, parameters.modulation_threshold_);
        EXPECT_FLOAT_EQ(actual.base_weight_, parameters.base_weight_);
        EXPECT_FLOAT_EQ(actual.active_weight_multiplier_, parameters.active_weight_multiplier_);
        EXPECT_FLOAT_EQ(actual.min_weight_, parameters.min_weight_);
        EXPECT_FLOAT_EQ(actual.max_weight_, parameters.max_weight_);
        EXPECT_EQ(actual.rising_, parameters.rising_);
        EXPECT_EQ(actual.impact_sum_, parameters.impact_sum_);
        EXPECT_FLOAT_EQ(actual.last_impact_sum_, parameters.last_impact_sum_);
        EXPECT_EQ(actual.accumulating_, parameters.accumulating_);
        EXPECT_EQ(actual.window_steps_, parameters.window_steps_);
        EXPECT_EQ(actual.window_stride_, parameters.window_stride_);
        EXPECT_EQ(actual.window_step_, parameters.window_step_);
        EXPECT_EQ(actual.window_position_, parameters.window_position_);
        EXPECT_EQ(actual.window_check_step_, parameters.window_check_step_);
        EXPECT_EQ(actual.impact_history_, parameters.impact_history_);
        EXPECT_EQ(actual.total_impact_, parameters.total_impact_);
        EXPECT_EQ(actual.activation_count_, parameters.activation_count_);
        EXPECT_EQ(actual.impact_sum_this_step_, parameters.impact_sum_this_step_);
        EXPECT_EQ(actual.impact_threshold_, parameters.impact_threshold_);
    }
}


TEST_F(AstrocyteSonata, ActiveModulationRoundTrip)
{
    check_active_modulation_roundtrip<knp::neuron_traits::AstrocyteSimple>(path_ / "simple");
    check_active_modulation_roundtrip<knp::neuron_traits::AstrocyteNonlinear>(path_ / "nonlinear");
}
