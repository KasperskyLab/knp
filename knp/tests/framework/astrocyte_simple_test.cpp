/**
 * @file astrocyte_simple_test.cpp
 * @brief Tests for simple astrocyte dynamics and synaptic modulation.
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
#include <knp/neuron-traits/all_traits.h>

#include <tests_common.h>

#include <algorithm>
#include <optional>
#include <vector>


namespace
{

using Astrocyte = knp::neuron_traits::AstrocyteSimple;
using AstrocyteParameters = knp::neuron_traits::neuron_parameters<Astrocyte>;
using AstrocytePopulation = knp::core::Population<Astrocyte>;
using DeltaProjection = knp::core::Projection<knp::synapse_traits::DeltaSynapse>;

class TestingBackendST : public knp::backends::single_threaded_cpu::SingleThreadedCPUBackend
{
public:
    void _init() override { knp::backends::single_threaded_cpu::SingleThreadedCPUBackend::_init(); }
};


std::vector<AstrocyteParameters> run_astrocyte(
    const AstrocyteParameters &parameters, size_t steps, const std::vector<float> &impacts = {},
    knp::synapse_traits::OutputType output_type = knp::synapse_traits::OutputType::EXCITATORY)
{
    const knp::core::UID population_uid, input_uid;
    AstrocytePopulation population{population_uid, [&parameters](size_t) { return parameters; }, 1};
    TestingBackendST backend;
    backend.subscribe<knp::core::messaging::SynapticImpactMessage>(population_uid, {input_uid});
    auto endpoint = backend.get_message_bus().create_endpoint();
    backend.load_populations({population});
    backend._init();
    const auto &state = std::get<AstrocytePopulation>(*backend.begin_populations())[0];
    std::vector<AstrocyteParameters> result;
    result.reserve(steps);
    for (size_t step = 0; step < steps; ++step)
    {
        if (step < impacts.size() && impacts[step] != 0)
        {
            const knp::core::messaging::SynapticImpact impact{0, impacts[step], output_type, 0, 0};
            endpoint.send_message(knp::core::messaging::SynapticImpactMessage{
                {input_uid, step}, knp::core::UID{false}, population_uid, true, {impact}});
        }
        backend._step();
        result.push_back(state);
    }
    return result;
}

}  // namespace


TEST(AstrocyteDynamics, AccumulationRiseDecayAndReactivation)
{
    AstrocyteParameters parameters;
    parameters.impact_threshold_ = 3;
    parameters.window_steps_ = 2;
    parameters.window_stride_ = 1;
    parameters.calcium_max_ = 2.F;
    parameters.calcium_step_ = 1.F;
    const std::vector<float> impacts{2, 1, 100, 100, 100, 3, 0};
    const std::vector<float> expected_calcium{0.F, 1.F, 2.F, 1.F, 0.F, 0.F, 1.F};
    const auto states = run_astrocyte(parameters, impacts.size(), impacts);
    ASSERT_EQ(states.size(), expected_calcium.size());
    for (size_t step = 0; step < states.size(); ++step) EXPECT_FLOAT_EQ(states[step].calcium_, expected_calcium[step]);
    EXPECT_EQ(states[0].impact_sum_, 2);
    EXPECT_EQ(states[1].activation_count_, 1);
    EXPECT_FALSE(states[2].rising_);
    EXPECT_EQ(states[4].total_impact_, 3);
    EXPECT_EQ(states[5].impact_sum_, 3);
    EXPECT_EQ(states.back().activation_count_, 2);
    EXPECT_EQ(states.back().total_impact_, 6);
    EXPECT_FLOAT_EQ(states[1].last_impact_sum_, 3.F);
    EXPECT_TRUE(states[1].accumulating_);
    EXPECT_FALSE(states[4].accumulating_);
    EXPECT_TRUE(states[5].accumulating_);
}


TEST(AstrocyteDynamics, SlidingWindowExpiresImpactsAndChecksEveryFiveSteps)
{
    AstrocyteParameters parameters;
    parameters.calcium_max_ = 2.F;
    parameters.calcium_step_ = 1.F;
    const size_t width = parameters.window_steps_;
    const size_t activation = width + parameters.window_stride_ - 1;
    const size_t pulse_end = activation + 3;
    std::vector<float> impacts(pulse_end + width + 1, 0);
    impacts[0] = parameters.impact_threshold_ - 1;
    impacts[width] = 1;
    impacts[width + 1] = parameters.impact_threshold_ - 1;
    std::fill(impacts.begin() + activation + 1, impacts.begin() + pulse_end + 1, 100.F);
    const auto states = run_astrocyte(parameters, impacts.size(), impacts);
    for (size_t step = 0; step < activation; ++step) EXPECT_FLOAT_EQ(states[step].calcium_, 0.F);
    EXPECT_EQ(states[width].impact_sum_, 1);
    EXPECT_EQ(states[width + 1].impact_sum_, parameters.impact_threshold_);
    EXPECT_FLOAT_EQ(states[activation].calcium_, parameters.calcium_step_);
    EXPECT_EQ(states[activation].activation_count_, 1);
    EXPECT_FLOAT_EQ(states[pulse_end].calcium_, 0.F);
    EXPECT_EQ(states[pulse_end].total_impact_, 2 * parameters.impact_threshold_ - 1);
    EXPECT_EQ(states.back().activation_count_, 1);
    EXPECT_EQ(states.back().impact_sum_, 0);
}


TEST(AstrocyteDynamics, FullWindowBeforeActivationAndInvalidWindowParameters)
{
    AstrocyteParameters parameters;
    const auto states = run_astrocyte(parameters, parameters.window_steps_, {parameters.impact_threshold_});
    for (size_t step = 0; step + 1 < states.size(); ++step) EXPECT_FLOAT_EQ(states[step].calcium_, 0.F);
    EXPECT_FLOAT_EQ(states.back().calcium_, parameters.calcium_step_);
    EXPECT_EQ(states.back().activation_count_, 1);
    parameters.window_steps_ = 0;
    EXPECT_THROW(run_astrocyte(parameters, 1), std::invalid_argument);
    parameters.window_steps_ = 50;
    parameters.window_stride_ = 0;
    EXPECT_THROW(run_astrocyte(parameters, 1), std::invalid_argument);
}


TEST(AstrocyteDynamics, ModulationIsSelectiveAndDoesNotCompound)
{
    AstrocyteParameters parameters;
    parameters.calcium_ = 0.1F;
    parameters.rising_ = true;
    parameters.calcium_step_ = 0.1F;
    parameters.active_weight_multiplier_ = 10.F;
    AstrocytePopulation population{[parameters](size_t) { return parameters; }, 1};
    const knp::core::UID neuron_uid;
    const std::vector<float> original_weights{0.2F, 0.00005F, -0.00005F, -0.2F, 0.F};
    auto generator = [&original_weights](size_t index) -> std::optional<DeltaProjection::Synapse> {
        return DeltaProjection::Synapse{
            {original_weights[index], 1, knp::synapse_traits::OutputType::EXCITATORY}, 0, 0};
    };
    DeltaProjection controlled{neuron_uid, neuron_uid, generator, original_weights.size()};
    DeltaProjection untouched{neuron_uid, neuron_uid, generator, original_weights.size()};
    population.get_tags()[knp::core::tags::astrocyte_modulated_projections_tag] =
        std::vector<knp::core::UID>{controlled.get_uid()};
    TestingBackendST backend;
    backend.load_populations({population});
    backend.load_projections({controlled, untouched});
    backend._init();
    auto &state = std::get<AstrocytePopulation>(*backend.begin_populations())[0];
    auto weight = [&backend](size_t index, size_t synapse_index = 0)
    {
        const auto &projection = std::get<DeltaProjection>((backend.begin_projections() + index)->arg_);
        return std::get<knp::core::synapse_data>(projection[synapse_index]).weight_;
    };
    backend._step();
    EXPECT_FLOAT_EQ(state.calcium_, parameters.modulation_threshold_);
    EXPECT_FLOAT_EQ(weight(0), 2.F);
    EXPECT_FLOAT_EQ(weight(1), 0.2F);
    const std::vector<float> active_weights{2.F, parameters.min_weight_, -parameters.min_weight_, -2.F, 0.F};
    for (size_t index = 0; index < original_weights.size(); ++index)
    {
        EXPECT_FLOAT_EQ(weight(0, index), active_weights[index]);
        EXPECT_FLOAT_EQ(weight(1, index), original_weights[index]);
    }
    backend._step();
    EXPECT_FLOAT_EQ(weight(0), 2.F);
    state.calcium_ = parameters.modulation_threshold_;
    state.rising_ = false;
    backend._step();
    EXPECT_LT(state.calcium_, parameters.modulation_threshold_);
    EXPECT_FLOAT_EQ(weight(0), 0.2F);
    EXPECT_FLOAT_EQ(weight(1), 0.2F);
    for (size_t index = 0; index < original_weights.size(); ++index)
    {
        EXPECT_FLOAT_EQ(weight(0, index), original_weights[index]);
        EXPECT_FLOAT_EQ(weight(1, index), original_weights[index]);
    }
}


TEST(AstrocyteDynamics, SharedProjectionDoesNotCompoundModulation)
{
    AstrocyteParameters parameters;
    parameters.calcium_ = 1.F;
    parameters.calcium_step_ = 0.1F;
    parameters.active_weight_multiplier_ = 2.F;
    AstrocytePopulation first{[parameters](size_t) { return parameters; }, 1};
    AstrocytePopulation second{[parameters](size_t) { return parameters; }, 1};
    const knp::core::UID neuron_uid;
    DeltaProjection projection{
        neuron_uid, neuron_uid,
        [](size_t) -> std::optional<DeltaProjection::Synapse> {
            return DeltaProjection::Synapse{{0.2F, 1, knp::synapse_traits::OutputType::EXCITATORY}, 0, 0};
        },
        1};
    const auto &tag = knp::core::tags::astrocyte_modulated_projections_tag;
    first.get_tags()[tag] = std::vector<knp::core::UID>{projection.get_uid()};
    second.get_tags()[tag] = std::vector<knp::core::UID>{projection.get_uid()};
    TestingBackendST backend;
    backend.load_populations({first, second});
    backend.load_projections({projection});
    backend._init();
    backend._step();
    const auto &controlled = std::get<DeltaProjection>(backend.begin_projections()->arg_);
    EXPECT_FLOAT_EQ(std::get<knp::core::synapse_data>(controlled[0]).weight_, 0.4F);
    const auto &weights =
        controlled.get_tags().get_tag<std::vector<float>>(knp::core::tags::astrocyte_projection_weights_tag);
    ASSERT_EQ(weights.size(), 1);
    EXPECT_FLOAT_EQ(weights[0], 0.2F);
    backend._step();
    EXPECT_FLOAT_EQ(std::get<knp::core::synapse_data>(controlled[0]).weight_, 0.4F);
    EXPECT_FLOAT_EQ(weights[0], 0.2F);
}


TEST(AstrocyteDynamics, SignedImpactsAndWindowExpiry)
{
    AstrocyteParameters parameters;
    parameters.window_steps_ = 4;
    parameters.window_stride_ = 1;
    parameters.impact_threshold_ = 1.F;
    const auto states = run_astrocyte(parameters, 6, {0.75F, -1.F, 0.5F, 0.5F, 0.F, 0.F});
    EXPECT_FLOAT_EQ(states[3].impact_sum_, 0.75F);
    EXPECT_FLOAT_EQ(states[4].impact_sum_, 0.F);
    EXPECT_EQ(states[4].activation_count_, 0);
    EXPECT_EQ(states[5].activation_count_, 1);
    EXPECT_FLOAT_EQ(states[5].total_impact_, 0.75F);
}


TEST(AstrocyteDynamics, SynapticImpactTypes)
{
    AstrocyteParameters parameters;
    parameters.window_steps_ = 1;
    parameters.impact_threshold_ = 0.F;
    using OutputType = knp::synapse_traits::OutputType;
    for (auto type :
         {OutputType::EXCITATORY, OutputType::INHIBITORY_CURRENT, OutputType::INHIBITORY_CONDUCTANCE,
          OutputType::DOPAMINE, OutputType::BLOCKING})
    {
        const auto states = run_astrocyte(parameters, 1, {1.5F}, type);
        const auto &state = states.back();
        const bool inhibitory = type == OutputType::INHIBITORY_CURRENT || type == OutputType::INHIBITORY_CONDUCTANCE;
        const float expected = type == OutputType::EXCITATORY ? 1.5F : (inhibitory ? -1.5F : 0.F);
        EXPECT_FLOAT_EQ(state.total_impact_, expected);
        EXPECT_EQ(state.activation_count_, type == OutputType::EXCITATORY ? 1 : 0);
    }
    const auto negative = run_astrocyte(parameters, 1, {-1.5F});
    EXPECT_FLOAT_EQ(negative.back().total_impact_, -1.5F);
    EXPECT_EQ(negative.back().activation_count_, 0);
    const auto unknown = run_astrocyte(parameters, 1, {1.5F}, static_cast<OutputType>(-1));
    EXPECT_FLOAT_EQ(unknown.back().total_impact_, 0.F);
    EXPECT_EQ(unknown.back().activation_count_, 0);
}


TEST(AstrocyteDynamics, InputSumRecordedBeforeReset)
{
    AstrocyteParameters parameters;
    parameters.window_steps_ = 1;
    parameters.impact_threshold_ = 0.25F;
    parameters.total_impact_ = 16777216.F;
    const auto states = run_astrocyte(parameters, 2, {0.25F, 1.F});
    EXPECT_EQ(states[0].activation_count_, 1);
    EXPECT_FLOAT_EQ(states[0].last_impact_sum_, 0.25F);
    EXPECT_FLOAT_EQ(states[0].total_impact_, parameters.total_impact_);
    EXPECT_TRUE(states[0].accumulating_);
    EXPECT_FLOAT_EQ(states[1].last_impact_sum_, 0.F);
    EXPECT_FALSE(states[1].accumulating_);
}
