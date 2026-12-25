/**
 * @file astrocyte_population_test.cpp
 * @brief Tests for astrocyte registration and population operations.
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
#include <knp/framework/normalization/neuron_accessors.h>
#include <knp/framework/normalization/neuron_normalizer.h>
#include <knp/neuron-traits/all_traits.h>

#include <tests_common.h>

#include <algorithm>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>


namespace
{

using Astrocyte = knp::neuron_traits::AstrocyteSimple;
using AstrocyteParameters = knp::neuron_traits::neuron_parameters<Astrocyte>;
using AstrocytePopulation = knp::core::Population<Astrocyte>;
using Neuron = knp::neuron_traits::BLIFATNeuron;
using NeuronPopulation = knp::core::Population<Neuron>;

static_assert(knp::neuron_traits::is_astrocyte_v<Astrocyte>);
static_assert(boost::mp11::mp_contains<knp::neuron_traits::AllNeurons, Astrocyte>::value);
static_assert(std::is_same_v<AstrocytePopulation::NeuronParameters, AstrocyteParameters>);
static_assert(std::is_same_v<NeuronPopulation::NeuronParameters, knp::neuron_traits::neuron_parameters<Neuron>>);

// Bindings require Population member-function pointer types.
static_assert(std::is_same_v<
              decltype(&NeuronPopulation::remove_neurons), void (NeuronPopulation::*)(const std::vector<size_t> &)>);
static_assert(std::is_same_v<decltype(&NeuronPopulation::remove_neuron), void (NeuronPopulation::*)(const size_t &)>);

template <typename T, typename = void>
struct HasMembranePotential : std::false_type
{
};

template <typename T>
struct HasMembranePotential<T, std::void_t<decltype(std::declval<T>().potential_)>> : std::true_type
{
};

static_assert(HasMembranePotential<NeuronPopulation::NeuronParameters>::value);
static_assert(!HasMembranePotential<AstrocyteParameters>::value);

class TestingBackendST : public knp::backends::single_threaded_cpu::SingleThreadedCPUBackend
{
public:
    void _init() override { knp::backends::single_threaded_cpu::SingleThreadedCPUBackend::_init(); }
};


template <class Model>
void check_controlled_synaptic_impacts()
{
    using Parameters = knp::neuron_traits::neuron_parameters<Model>;
    using Population = knp::core::Population<Model>;
    using Projection = knp::core::Projection<knp::synapse_traits::DeltaSynapse>;
    using OutputType = knp::synapse_traits::OutputType;
    Parameters parameters;
    parameters.active_weight_multiplier_ = 2.F;
    if constexpr (std::is_same_v<Model, knp::neuron_traits::AstrocyteSimple>)
    {
        parameters.calcium_ = 0.125F;
        parameters.calcium_max_ = 0.25F;
        parameters.calcium_step_ = 0.125F;
        parameters.rising_ = true;
    }
    else
    {
        parameters.pulse_active_ = true;
        parameters.amplitude_ = parameters.amplitude_max_;
        parameters.pulse_time_ = 2.F * parameters.pulse_time_scale_;
        parameters.pulse_duration_ = parameters.pulse_time_ + 2.F;
    }
    Population astrocytes{[parameters](size_t) { return parameters; }, 1};
    NeuronPopulation neurons{
        [](size_t /*index*/)  // NOLINT(readability/casting)
        {
            auto values = knp::neuron_traits::neuron_parameters<Neuron>{};
            values.activation_threshold_ = 100.F;
            return values;
        },
        3};
    const knp::core::UID source_uid;
    Projection controlled{
        source_uid, neurons.get_uid(),
        [](size_t index) -> std::optional<Projection::Synapse>
        {
            if (index == 0) return Projection::Synapse{{0.5F, 4, OutputType::EXCITATORY}, 0, 2};
            if (index == 1) return Projection::Synapse{{0.125F, 4, OutputType::INHIBITORY_CURRENT}, 0, 0};
            return Projection::Synapse{{0.25F, 1, OutputType::EXCITATORY}, 0, 0};
        },
        3};
    Projection untouched{
        source_uid, neurons.get_uid(),
        [](size_t) -> std::optional<Projection::Synapse> {
            return Projection::Synapse{{0.25F, 4, OutputType::EXCITATORY}, 0, 1};
        },
        1};
    astrocytes.get_tags()[knp::core::tags::astrocyte_modulated_projections_tag] =
        std::vector<knp::core::UID>{controlled.get_uid()};
    TestingBackendST backend;
    backend.load_populations({neurons, astrocytes});
    backend.load_projections({controlled, untouched});
    backend._init();
    auto endpoint = backend.get_message_bus().create_endpoint();
    const auto &state = std::get<Population>(*(backend.begin_populations() + 1))[0];
    const auto &loaded_projection = std::get<Projection>(backend.begin_projections()->arg_);
    endpoint.send_message(knp::core::messaging::SpikeMessage{{source_uid, 0}, {0}});
    for (size_t step = 0; step < 5; ++step)
    {
        backend._step();
        if (step < 4) EXPECT_FLOAT_EQ(state.total_impact_, 0.F);
        if (step == 0) EXPECT_FLOAT_EQ(std::get<knp::core::synapse_data>(loaded_projection[0]).weight_, 1.F);
    }
    EXPECT_FLOAT_EQ(state.total_impact_, 0.75F);
    EXPECT_FLOAT_EQ(state.impact_sum_, 0.75F);
    EXPECT_FLOAT_EQ(std::get<knp::core::synapse_data>(loaded_projection[0]).weight_, 0.5F);
    const auto &loaded_neurons = std::get<NeuronPopulation>(*backend.begin_populations());
    EXPECT_DOUBLE_EQ(loaded_neurons[0].potential_, -0.25);
    EXPECT_DOUBLE_EQ(loaded_neurons[1].potential_, 0.25);
    EXPECT_DOUBLE_EQ(loaded_neurons[2].potential_, 1.0);
}

}  // namespace


TEST(AstrocytePopulation, CommonRegistryAndPopulationAPI)
{
    EXPECT_TRUE((boost::mp11::mp_contains<knp::neuron_traits::AllNeurons, Astrocyte>::value));
    EXPECT_EQ(
        boost::mp11::mp_size<knp::core::AllPopulations>::value,
        boost::mp11::mp_size<knp::neuron_traits::AllNeurons>::value);

    AstrocytePopulation population{[](size_t) { return AstrocyteParameters{}; }, 2};
    auto parameters = population.get_neurons_parameters();
    parameters[1].calcium_ = 17.F;
    population.set_neurons_parameters(parameters);
    EXPECT_FLOAT_EQ(population.get_neuron_parameters(1).calcium_, 17.F);
    population.add_neurons([](size_t) { return AstrocyteParameters{}; }, 1);
    population.remove_neuron(0);
    EXPECT_EQ(population.size(), 2);
    EXPECT_FLOAT_EQ(population[0].calcium_, 17.F);
}


TEST(AstrocytePopulation, BackendRegistersAstrocyteModels)
{
    using Backend = knp::backends::single_threaded_cpu::SingleThreadedCPUBackend;
    EXPECT_TRUE((boost::mp11::mp_contains<Backend::SupportedNeurons, Astrocyte>::value));

    Backend backend;
    const auto neurons = backend.get_supported_neurons();
    EXPECT_NE(std::find(neurons.begin(), neurons.end(), "AstrocyteSimple"), neurons.end());
}


TEST(AstrocytePopulation, NeuronNormalizationPreservesAstrocyteState)
{
    NeuronPopulation neurons{
        [](size_t index)
        {
            auto parameters = knp::neuron_traits::neuron_parameters<Neuron>{};
            parameters.potential_ = 2.F + 2.F * static_cast<float>(index);
            return parameters;
        },
        2};
    const auto neuron_uid = neurons.get_uid();
    AstrocytePopulation astrocytes{
        [](size_t /*index*/)  // NOLINT(readability/casting)
        {
            auto parameters = AstrocyteParameters{};
            parameters.calcium_ = 23.F;
            return parameters;
        },
        1};
    const auto astrocyte_uid = astrocytes.get_uid();
    knp::framework::Network network;
    network.add_population(std::move(neurons));
    network.add_population(std::move(astrocytes));

    knp::framework::normalization::normalize_neurons<
        knp::framework::normalization::PotentialAccessor, knp::framework::normalization::PotentialAccessor>(
        network, knp::framework::normalization::Rescaler<float>(2.F, 4.F, 0.F, 1.F));

    const auto &normalized = network.get_population<Neuron>(neuron_uid);
    EXPECT_FLOAT_EQ(normalized[0].potential_, 0.F);
    EXPECT_FLOAT_EQ(normalized[1].potential_, 1.F);
    EXPECT_FLOAT_EQ(network.get_population<Astrocyte>(astrocyte_uid)[0].calcium_, 23.F);
}


TEST(AstrocytePopulation, SimpleReceivesControlledSynapticImpacts)
{
    check_controlled_synaptic_impacts<knp::neuron_traits::AstrocyteSimple>();
}


TEST(AstrocytePopulation, NonlinearReceivesControlledSynapticImpacts)
{
    check_controlled_synaptic_impacts<knp::neuron_traits::AstrocyteNonlinear>();
}
